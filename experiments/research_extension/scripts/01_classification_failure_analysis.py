from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


BASE = Path("experiments/independent_evaluation")
WORK = Path("experiments/research_extension")

TABLES = WORK / "outputs/tables"
FIGURES = WORK / "outputs/figures"
VALIDATED = WORK / "outputs/validated"

CLOSURE = (
    BASE / "outputs/validated/"
    "phase10_06_scientific_closure_manifest.json"
)

EXPECTED_CLOSURE_HASH = (
    "2968afebc1fc318c4548d101d42b08ccb"
    "3bdffc7a6bae5338d262a3a16699e12"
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


def verify(path, expected):

    path = Path(path)

    check(
        f"Verified: {path.name}",
        path.is_file() and sha256(path) == expected
    )

    SOURCES[str(path)] = expected


def save_table(frame, name):

    path = TABLES / f"01_{name}.csv"

    frame.to_csv(path, index=False)

    SAVED.append(path)


def safe_ratio(a, b):

    return a / b if b else np.nan


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 11 | EXTENDED DSHC RESEARCH")
print("01 | CLASSIFICATION FAILURE ANALYSIS")
print("=" * 72)

# 1. Verify the original scientific closure.

verify(CLOSURE, EXPECTED_CLOSURE_HASH)

closure = json.loads(CLOSURE.read_text())

check(
    "Phase 10 scientifically closed",
    closure["status"] == "SCIENTIFICALLY_CLOSED"
)

check(
    "Original primary specifications preserved",
    closure["primary_specifications_changed"] is False
)

for path, digest in closure["verified_artifacts"].items():

    verify(path, digest)

print("Original Phase 10 artifact integrity: PASS")

# 2. Register the extension scope.

protocol = {
    "research_name": "DSHC",
    "phase": 11,
    "original_phase10_preserved": True,
    "original_closure_sha256": EXPECTED_CLOSURE_HASH,
    "research_role": "POST_TEST_EXPLORATORY_EXTENSION",
    "additional_training_this_step": False,
    "original_hypotheses_changed": False,
    "gold_labels_used_for_diagnostics_only": True,
    "fresh_independent_validation_required": True,
    "objective": (
        "Investigate classification failures and identify "
        "limitations affecting selective hierarchical automation."
    )
}

protocol_path = (
    WORK / "configs/01_extension_failure_analysis_protocol.json"
)

content = json.dumps(protocol, indent=2, sort_keys=True)

if protocol_path.exists():

    check(
        "Extension protocol unchanged",
        protocol_path.read_text() == content
    )

else:

    protocol_path.write_text(content)

SOURCES[str(protocol_path)] = sha256(protocol_path)

# 3. Recover locked empirical supervision.

outcome_path = (
    BASE / "outputs/validated/"
    "phase10_outer_test_outcome_manifest.json"
)

check(
    "Outcome manifest inherited from Phase 10",
    str(outcome_path) in SOURCES
    or str(outcome_path.resolve()) in SOURCES
)

outcome = json.loads(outcome_path.read_text())

frames = []

expected_folds = {
    1: 562,
    2: 507,
    3: 657
}

for fold, expected in expected_folds.items():

    filename = (
        f"test_outer_{fold:02d}_evaluation_supervision.csv"
    )

    matches = [
        item for item in outcome["exported_artifacts"]
        if Path(item["path"]).name == filename
    ]

    check(
        f"Fold {fold}: unique supervision artifact",
        len(matches) == 1
    )

    item = matches[0]

    verify(item["path"], item["sha256"])

    frame = pd.read_csv(
        item["path"],
        dtype={"requirementID": str}
    )

    check(
        f"Fold {fold}: expected population",
        len(frame) == expected
    )

    frame["diagnostic_fold"] = fold

    frames.append(frame)

data = pd.concat(frames, ignore_index=True)

check(
    "Complete unique held-out population",
    len(data) == 1726
    and data["requirementID"].is_unique
)

# 4. Recover child-level predictions.

gold_columns = [
    col for col in data.columns
    if col.startswith("gold__child__")
]

labels = [
    col.removeprefix("gold__")
    for col in gold_columns
]

prediction_columns = [
    f"pred__{label}" for label in labels
]

prevalence_columns = [
    f"prevalence__{label}" for label in labels
]

check("Complete child taxonomy", len(labels) == 40)

check(
    "Prediction schema aligned",
    set(prediction_columns) <= set(data.columns)
)

check(
    "Training prevalence schema aligned",
    set(prevalence_columns) <= set(data.columns)
)

gold_raw = data[gold_columns].to_numpy(dtype=float)

pred_raw = data[prediction_columns].to_numpy(dtype=float)

prevalence = data[
    prevalence_columns
].to_numpy(dtype=float)

check(
    "Binary gold labels",
    np.isin(gold_raw, [0, 1]).all()
)

check(
    "Binary predictions",
    np.isin(pred_raw, [0, 1]).all()
)

check(
    "Valid training prevalence",
    np.isfinite(prevalence).all()
    and ((prevalence >= 0) & (prevalence <= 1)).all()
)

gold = gold_raw.astype(bool)
pred = pred_raw.astype(bool)

gold_count = gold.sum(axis=1)
pred_count = pred.sum(axis=1)

check(
    "Gold child sets are nonempty",
    (gold_count > 0).all()
)

tp = (gold & pred).sum(axis=1)
fp = (~gold & pred).sum(axis=1)
fn = (gold & ~pred).sum(axis=1)

error = (fp + fn) > 0

check(
    "Original exact-set errors reproduced",
    np.array_equal(
        error.astype(int),
        data["child_exact_set_error"].to_numpy(dtype=int)
    )
)

check(
    "Original classification error count",
    error.sum() == 1393
)

# 5. Mutually exclusive classification failures.

failure_type = np.select(
    [
        ~error,
        pred_count == 0,
        (fn > 0) & (fp == 0),
        (fp > 0) & (fn == 0),
        (fp > 0) & (fn > 0)
    ],
    [
        "EXACT_MATCH",
        "EMPTY_PREDICTION",
        "OMISSION_ONLY",
        "ADDITION_ONLY",
        "MIXED_ERROR"
    ],
    default="UNDEFINED"
)

check(
    "All failure categories assigned",
    not np.any(failure_type == "UNDEFINED")
)

failure_types = [
    "EXACT_MATCH",
    "EMPTY_PREDICTION",
    "OMISSION_ONLY",
    "ADDITION_ONLY",
    "MIXED_ERROR"
]

failure_profiles = []

populations = [
    ("POOLED", np.ones(len(data), dtype=bool))
]

for fold in [1, 2, 3]:

    populations.append((
        f"FOLD_{fold}",
        data["diagnostic_fold"].eq(fold).to_numpy()
    ))

for scope, mask in populations:

    total = int(mask.sum())
    total_errors = int((error & mask).sum())

    for category in failure_types:

        count = int(
            ((failure_type == category) & mask).sum()
        )

        failure_profiles.append({
            "scope": scope,
            "failure_type": category,
            "records": count,
            "population": total,
            "population_fraction": safe_ratio(count, total),
            "error_fraction": (
                safe_ratio(count, total_errors)
                if category != "EXACT_MATCH"
                else np.nan
            )
        })

failure_profiles = pd.DataFrame(failure_profiles)

# 6. Analyze training label support.

training_absent = prevalence == 0

absent_gold = gold & training_absent
supported_gold = gold & ~training_absent

any_absent = absent_gold.any(axis=1)

check(
    "Original training support reproduced",
    np.array_equal(
        any_absent.astype(int),
        data[
            "any_training_absent_gold_label"
        ].to_numpy(dtype=int)
    )
)

support_profiles = []

for mask, label in [
    (~any_absent, "ALL_GOLD_LABELS_SUPPORTED"),
    (any_absent, "TRAINING_ABSENT_LABEL_PRESENT")
]:

    support_profiles.append({
        "support_group": label,
        "records": int(mask.sum()),
        "classification_errors": int((error & mask).sum()),
        "empty_predictions": int(
            ((pred_count == 0) & mask).sum()
        ),
        "error_rate": safe_ratio(
            int((error & mask).sum()),
            int(mask.sum())
        )
    })

support_profiles = pd.DataFrame(support_profiles)

# 7. Analyze individual child categories.

label_profiles = []

for j, label in enumerate(labels):

    true_positive = int(
        (gold[:, j] & pred[:, j]).sum()
    )

    false_positive = int(
        (~gold[:, j] & pred[:, j]).sum()
    )

    false_negative = int(
        (gold[:, j] & ~pred[:, j]).sum()
    )

    label_profiles.append({
        "child_label": label.removeprefix("child__"),
        "gold_support": int(gold[:, j].sum()),
        "predicted_support": int(pred[:, j].sum()),
        "true_positives": true_positive,
        "false_positives": false_positive,
        "false_negatives": false_negative,
        "absent_training_gold_occurrences": int(
            absent_gold[:, j].sum()
        ),
        "supported_but_missed": int(
            (supported_gold[:, j] & ~pred[:, j]).sum()
        ),
        "precision": safe_ratio(
            true_positive,
            true_positive + false_positive
        ),
        "recall": safe_ratio(
            true_positive,
            true_positive + false_negative
        ),
        "f1": safe_ratio(
            2 * true_positive,
            2 * true_positive
            + false_positive
            + false_negative
        )
    })

label_profiles = pd.DataFrame(label_profiles)

# 8. Analyze rarity using fold-specific training prevalence.

bands = [
    ("ABSENT", prevalence == 0),
    (
        "0-1%",
        (prevalence > 0) & (prevalence <= 0.01)
    ),
    (
        "1-5%",
        (prevalence > 0.01) & (prevalence <= 0.05)
    ),
    (
        "5-10%",
        (prevalence > 0.05) & (prevalence <= 0.10)
    ),
    (">10%", prevalence > 0.10)
]

rarity_profiles = []

for name, band in bands:

    occurrences = gold & band
    detected = occurrences & pred

    total = int(occurrences.sum())
    correct = int(detected.sum())

    rarity_profiles.append({
        "training_prevalence_band": name,
        "gold_occurrences": total,
        "correctly_predicted": correct,
        "missed_occurrences": total - correct,
        "label_recall": safe_ratio(correct, total),
        "omission_rate": safe_ratio(total - correct, total)
    })

rarity_profiles = pd.DataFrame(rarity_profiles)

check(
    "All gold occurrences accounted for",
    rarity_profiles["gold_occurrences"].sum()
    == gold.sum()
)

check(
    "All correct child predictions accounted for",
    rarity_profiles["correctly_predicted"].sum()
    == tp.sum()
)

# 9. Save diagnostic outputs.

save_table(failure_profiles, "failure_type_profiles")
save_table(support_profiles, "training_support_failures")
save_table(label_profiles, "child_label_failure_profiles")
save_table(rarity_profiles, "label_rarity_profiles")

# 10. Diagnostic figure.

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False
})

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

pooled = failure_profiles.loc[
    failure_profiles["scope"].eq("POOLED")
].copy()

display_labels = [
    "Exact match",
    "Empty prediction",
    "Omission only",
    "Addition only",
    "Mixed error"
]

bars = axes[0].barh(
    display_labels,
    pooled["records"],
    color=[
        "#39846A",
        "#BB4545",
        "#D18B32",
        "#3568A8",
        "#83909E"
    ]
)

axes[0].bar_label(bars, padding=3, fontsize=9)
axes[0].invert_yaxis()
axes[0].set_xlim(0, pooled["records"].max() * 1.18)
axes[0].set_xlabel("Requirements")
axes[0].set_title("Child classification failure decomposition")

valid_rarity = rarity_profiles.loc[
    rarity_profiles["gold_occurrences"] > 0
]

bars = axes[1].bar(
    valid_rarity["training_prevalence_band"],
    valid_rarity["omission_rate"] * 100,
    color="#3568A8"
)

axes[1].bar_label(
    bars,
    fmt="%.1f%%",
    padding=3,
    fontsize=9
)

axes[1].set_ylim(0, 115)
axes[1].set_ylabel("Gold label omission rate (%)")
axes[1].set_xlabel("Fold-specific training prevalence")
axes[1].set_title("Label rarity and omission")

fig.tight_layout()

for suffix in ["png", "pdf"]:

    path = (
        FIGURES /
        f"01_classification_failure_analysis.{suffix}"
    )

    fig.savefig(path, dpi=300, bbox_inches="tight")

    SAVED.append(path)

plt.close(fig)

# 11. Register diagnostic manifest.

validation_path = (
    VALIDATED / "01_failure_analysis_validation_checks.csv"
)

pd.DataFrame(CHECKS).to_csv(
    validation_path, index=False
)

SAVED.append(validation_path)

SOURCES[str(Path(__file__))] = sha256(__file__)

manifest = {
    "research_name": "DSHC",
    "phase": 11,
    "status": "EXPLORATORY_FAILURE_ANALYSIS_COMPLETED",
    "records": len(data),
    "child_labels": len(labels),
    "original_phase10_preserved": True,
    "additional_model_training": False,
    "fresh_independent_validation_required": True,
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
    VALIDATED / "01_failure_analysis_manifest.json"
)

manifest_path.write_text(
    json.dumps(manifest, indent=2)
)

# 12. Final summary.

print("\n" + "=" * 72)
print("01 | FINAL CLASSIFICATION FAILURE SUMMARY")
print("=" * 72)

print(f"Requirements analyzed        : {len(data)}")
print(f"Child categories             : {len(labels)}")
print(f"Exact-set errors             : {int(error.sum())}")
print(f"Empty predictions            : {int((pred_count == 0).sum())}")
print(f"Gold label occurrences       : {int(gold.sum())}")
print(f"Missed gold labels           : {int(fn.sum())}")
print(f"False-positive labels        : {int(fp.sum())}")
print(f"Training-absent gold labels  : {int(absent_gold.sum())}")
print(f"Supported gold labels missed : {int((supported_gold & ~pred).sum())}")
print(f"Validation checks            : {len(CHECKS)}")
print("Failed validation checks     : 0")

print("\nFAILURE DECOMPOSITION")
print(
    pooled[
        [
            "failure_type",
            "records",
            "population_fraction",
            "error_fraction"
        ]
    ].to_string(index=False)
)

print("\nTRAINING SUPPORT PROFILES")
print(support_profiles.to_string(index=False))

print("\nLABEL RARITY AND OMISSIONS")
print(rarity_profiles.to_string(index=False))

print("\nTOP 10 CATEGORIES BY MISSED GOLD LABELS")
print(
    label_profiles.sort_values(
        "false_negatives",
        ascending=False
    ).head(10)[
        [
            "child_label",
            "gold_support",
            "false_negatives",
            "recall"
        ]
    ].to_string(index=False)
)

print("\nRESEARCH STATUS")
print("Original Phase 10 research    : PRESERVED")
print("Extended failure analysis     : COMPLETED")
print("Research role                 : EXPLORATORY")
print("Additional model training     : NO")
print("Frozen artifacts modified     : NO")

print("\nManifest checksum:")
print(sha256(manifest_path))

print("\n" + "=" * 72)
print("01 | CLASSIFICATION FAILURE ANALYSIS COMPLETED")
print("=" * 72)
