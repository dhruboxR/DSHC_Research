from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json

import numpy as np
import pandas as pd

from sklearn.metrics import (
    f1_score,
    average_precision_score
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"

BASE = ROOT / "experiments/baselines"
ASSOC = ROOT / "experiments/defect_error_association"
ERROR = ROOT / "experiments/error_prediction"
SELECT = ROOT / "experiments/selective_classification"
WORK = ROOT / "experiments/robustness"

OUT = WORK / "outputs"
V = OUT / "validated"
T = OUT / "tables"
F = OUT / "figures"
C = WORK / "configs"

FREEZE = ROOT / "dataset/preparation/outputs/frozen/DSHC_v1"

META = [
    "outer_fold",
    "crossfit_fold",
    "requirementID",
    "projectID",
    "leakage_group"
]

FOLDS = {1: 860, 2: 934, 3: 779}

CHECKS, SAVED, VERIFIED = [], [], {}

MANIFEST = V / "01_baseline_failure_diagnostics_manifest.json"


def sha256(path):

    h = hashlib.sha256()

    with path.open("rb") as f:

        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)

    return h.hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def read_csv(path, **kwargs):

    return pd.read_csv(
        path,
        dtype={
            "requirementID": str,
            "projectID": str,
            "leakage_group": str
        },
        keep_default_na=False,
        **kwargs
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

    path.parent.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(data).to_csv(path, index=False)

    SAVED.append(path)


def save_json(path, data):

    path.write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
            allow_nan=False
        )
    )

    SAVED.append(path)


def verified_file(path):

    relative = str(path.relative_to(ROOT))

    check(
        f"Verified source: {relative}",
        relative in VERIFIED
        and sha256(path) == VERIFIED[relative]
    )

    return path


def save_figure(filename):

    path = F / filename

    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()

    SAVED.append(path)


def safe_ratio(numerator, denominator):

    return (
        float(numerator / denominator)
        if denominator > 0 else np.nan
    )


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 8 | ABLATION AND ROBUSTNESS EVALUATION")
print("01 | BASELINE WEAKNESS AND LABEL SCARCITY")
print("=" * 72)


# ============================================================
# 1. ARTIFACT VERIFICATION
# ============================================================

check(
    "No subsequent Phase 8 manifests",
    not any(
        p.name[:2].isdigit()
        and int(p.name[:2]) >= 2
        for p in V.glob("*manifest.json")
    )
)

for directory in [
    BASE / "outputs/validated",
    ASSOC / "outputs/validated",
    ERROR / "outputs/validated",
    SELECT / "outputs/validated",
    V
]:

    for path in sorted(directory.glob("*manifest.json")):

        if directory == V and path.name.startswith("01_"):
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

            check(
                f"Artifact integrity: {relative}",
                sha256(ROOT / relative) == expected
            )

            if relative in VERIFIED:

                check(
                    f"Consistent checksum: {relative}",
                    VERIFIED[relative] == expected
                )

            VERIFIED[relative] = expected


release_path = FREEZE / "DSHC_v1_release_manifest.json"

release = read_json(release_path)
release_hash = sha256(release_path)

initial = read_json(
    V / "00_phase8_workspace_manifest.json"
)

check(
    "Phase 8 workspace initialized",
    initial["phase8_workspace_initialized"]
)

check(
    "Frozen release unchanged",
    release_hash == initial["frozen_release_manifest_sha256"]
)

inventory = {
    item["path"]: item["sha256"]
    for item in release["artifacts"]
}

check("Frozen artifact count", len(inventory) == 422)

for relative, expected in inventory.items():

    check(
        f"Frozen artifact integrity: {relative}",
        sha256(FREEZE / relative) == expected
    )


def frozen_file(filename):

    matches = [
        relative for relative in inventory
        if Path(relative).name == filename
    ]

    check(
        f"Unique frozen source: {filename}",
        len(matches) == 1
    )

    return FREEZE / matches[0]


# ============================================================
# 2. AUTHORIZATION AND TAXONOMY
# ============================================================

auth = read_json(
    verified_file(C / "00_phase8_authorization.json")
)

check(
    "Baseline failure audit authorized",
    auth["development_baseline_failure_audit_allowed"]
)

check(
    "Primary classifier preserved",
    auth["primary_classifier"] == "B02"
)

check(
    "Primary threshold modification prohibited",
    not auth["primary_threshold_modification_allowed"]
)

check(
    "Empirical training remains blocked",
    not auth["empirical_robustness_training_allowed"]
    and not auth["joint_model_training_allowed"]
)

check(
    "Reserved evaluation remains blocked",
    not auth["outer_test_access_allowed"]
    and not auth["reserved_calibration_access_allowed"]
    and not auth["formal_hypothesis_testing_allowed"]
)

taxonomy = read_json(
    frozen_file("03_hierarchical_taxonomy.json")
)

parents = taxonomy["parent_labels"]
children = taxonomy["child_labels"]

parent_targets = taxonomy["parent_target_columns"]
child_targets = taxonomy["child_target_columns"]

targets = parent_targets + child_targets
labels = parents + children

check(
    "Frozen taxonomy dimensions",
    len(parents) == len(parent_targets) == 9
    and len(children) == len(child_targets) == 40
    and len(set(targets)) == 49
)

THRESHOLD = 0.5

# Descriptive prevalence bands, not new model thresholds.
BANDS = [
    "ABSENT",
    "GT_0_TO_1_PERCENT",
    "GT_1_TO_5_PERCENT",
    "GT_5_TO_10_PERCENT",
    "GT_10_PERCENT"
]


def prevalence_band(values):

    return np.select(
        [
            values == 0,
            values <= 0.01,
            values <= 0.05,
            values <= 0.10
        ],
        BANDS[:4],
        default=BANDS[4]
    )


# ============================================================
# 3. DEVELOPMENT BASELINE FAILURE AUDIT
# ============================================================

fold_profiles = []
label_profiles = []
requirement_profiles = []
support_profiles = []
crossfit_profiles = []
band_profiles = []

prediction_columns = [
    f"B02__pred__{target}"
    for target in targets
]

probability_columns = [
    f"B02__prob__{target}"
    for target in targets
]

trainable_columns = [
    f"B02__trainable__{target}"
    for target in targets
]

prevalence_columns = [
    f"B02__prevalence__{target}"
    for target in targets
]

for fold, expected in FOLDS.items():

    op_path = verified_file(
        BASE / "outputs/predictions/integrated"
        / f"fold_{fold}"
        / "06_traditional_operational_predictions.csv"
    )

    gold_path = verified_file(
        BASE / "outputs/metrics/integrated"
        / f"fold_{fold}"
        / "06_traditional_gold_outcomes.csv"
    )

    association_path = verified_file(
        ASSOC / "outputs/validated"
        / f"fold_{fold}"
        / "01_association_dataset.csv"
    )

    candidate_path = verified_file(
        SELECT / "outputs/validated"
        / f"fold_{fold}"
        / "04A_reconciled_hierarchical_candidates.csv"
    )

    operational = read_csv(
        op_path,
        usecols=(
            META
            + prediction_columns
            + probability_columns
            + trainable_columns
            + prevalence_columns
        )
    )

    gold = read_csv(
        gold_path,
        usecols=META + targets
    )

    association = read_csv(
        association_path,
        usecols=META + [
            "child_exact_set_error",
            "any_training_absent_gold_label"
        ]
    )

    candidates = read_csv(candidate_path)

    def align(frame):

        check(
            f"Fold {fold}: unique requirement IDs",
            frame["requirementID"].is_unique
        )

        check(
            f"Fold {fold}: matching requirement population",
            set(frame["requirementID"])
            == set(operational["requirementID"])
        )

        return (
            frame.set_index("requirementID")
            .loc[operational["requirementID"]]
            .reset_index()
        )

    gold = align(gold)
    association = align(association)
    candidates = align(candidates)

    check(
        f"Fold {fold}: population and metadata integrity",
        len(operational) == expected
        and operational["requirementID"].is_unique
        and operational["outer_fold"].eq(fold).all()
        and operational[META].equals(gold[META])
        and operational[META].equals(association[META])
        and operational[META].equals(candidates[META])
    )

    y = gold[targets].to_numpy(dtype=float)

    pred = operational[
        prediction_columns
    ].to_numpy(dtype=float)

    prob = operational[
        probability_columns
    ].to_numpy(dtype=float)

    trainable = operational[
        trainable_columns
    ].to_numpy(dtype=float)

    prevalence = operational[
        prevalence_columns
    ].to_numpy(dtype=float)

    check(
        f"Fold {fold}: binary matrices",
        np.isin(y, [0, 1]).all()
        and np.isin(pred, [0, 1]).all()
        and np.isin(trainable, [0, 1]).all()
    )

    check(
        f"Fold {fold}: valid probability matrices",
        np.isfinite(prob).all()
        and np.isfinite(prevalence).all()
        and ((prob >= 0) & (prob <= 1)).all()
        and ((prevalence >= 0) & (prevalence <= 1)).all()
    )

    check(
        f"Fold {fold}: frozen threshold reproduced",
        np.array_equal(
            pred,
            (prob >= THRESHOLD).astype(int)
        )
    )

    check(
        f"Fold {fold}: training support mask reproduced",
        np.array_equal(
            trainable.astype(bool),
            (prevalence > 0) & (prevalence < 1)
        )
    )

    check(
        f"Fold {fold}: constant probability fallback",
        np.allclose(
            prob[trainable == 0],
            prevalence[trainable == 0],
            atol=1e-12,
            rtol=0
        )
    )

    # Isolate child-level predictions.

    yc = y[:, 9:].astype(bool)
    pc = pred[:, 9:].astype(bool)

    qc = prob[:, 9:]
    vc = prevalence[:, 9:]

    check(
        f"Fold {fold}: nonempty gold child sets",
        yc.any(axis=1).all()
    )

    errors = (yc != pc).any(axis=1)

    omission = yc & ~pc
    commission = pc & ~yc

    empty = ~pc.any(axis=1)

    absent_gold = yc & (vc == 0)
    absent_omission = omission & (vc == 0)

    supported_omission = omission & (vc > 0)

    rare_gold = yc & (vc > 0) & (vc <= 0.01)

    rare_omission = (
        omission & (vc > 0) & (vc <= 0.01)
    )

    absent_slots = absent_gold.any(axis=1)

    check(
        f"Fold {fold}: previous exact-set errors reproduced",
        np.array_equal(
            errors.astype(int),
            association[
                "child_exact_set_error"
            ].to_numpy(dtype=int)
        )
    )

    check(
        f"Fold {fold}: previous structural errors reproduced",
        np.array_equal(
            absent_slots.astype(int),
            association[
                "any_training_absent_gold_label"
            ].to_numpy(dtype=int)
        )
    )

    check(
        f"Fold {fold}: absent labels cannot be emitted",
        not pc[vc == 0].any()
    )

    check(
        f"Fold {fold}: structural errors confirmed",
        errors[absent_slots].all()
    )

    check(
        f"Fold {fold}: all omissions decomposed",
        np.array_equal(
            omission,
            absent_omission | supported_omission
        )
    )

    # Parent and child classification metrics.

    for level, columns in [
        ("PARENT", slice(0, 9)),
        ("CHILD", slice(9, 49))
    ]:

        yy = y[:, columns]
        pp = pred[:, columns]

        fold_profiles.append({
            "outer_fold": fold,
            "level": level,
            "records": expected,

            "micro_f1": float(
                f1_score(
                    yy, pp,
                    average="micro",
                    zero_division=0
                )
            ),

            "macro_f1": float(
                f1_score(
                    yy, pp,
                    average="macro",
                    zero_division=0
                )
            ),

            "exact_set_error_rate": float(
                (yy != pp).any(axis=1).mean()
            ),

            "empty_prediction_rate": float(
                (pp.sum(axis=1) == 0).mean()
            ),

            "gold_label_assignments": int(yy.sum()),

            "predicted_label_assignments": int(pp.sum()),

            "active_gold_labels": int(
                (yy.sum(axis=0) > 0).sum()
            ),

            "emitted_labels": int(
                (pp.sum(axis=0) > 0).sum()
            )
        })

    # Detailed requirement-level failure profiles.

    rows = operational[META].copy()

    rows["gold_child_count"] = yc.sum(axis=1)
    rows["predicted_child_count"] = pc.sum(axis=1)

    rows["child_exact_set_error"] = errors.astype(int)
    rows["empty_child_prediction"] = empty.astype(int)

    rows["omitted_children"] = omission.sum(axis=1)

    rows["false_positive_children"] = commission.sum(axis=1)

    rows["training_absent_gold_children"] = (
        absent_gold.sum(axis=1)
    )

    rows["training_absent_omissions"] = (
        absent_omission.sum(axis=1)
    )

    rows["training_supported_omissions"] = (
        supported_omission.sum(axis=1)
    )

    rows["rare_gold_children"] = rare_gold.sum(axis=1)

    rows["rare_child_omissions"] = rare_omission.sum(axis=1)

    rows["maximum_child_probability"] = qc.max(axis=1)

    rows["maximum_parent_probability"] = prob[:, :9].max(axis=1)

    rows["mean_gold_child_probability"] = (
        (qc * yc).sum(axis=1) / yc.sum(axis=1)
    )

    rows["maximum_gold_child_probability"] = (
        np.where(yc, qc, -1).max(axis=1)
    )

    rows["error_pattern"] = np.select(
        [
            ~errors,
            absent_slots,
            empty,
            omission.any(axis=1) & commission.any(axis=1),
            omission.any(axis=1)
        ],
        [
            "EXACT_MATCH",
            "TRAINING_ABSENT_GOLD",
            "EMPTY_CHILD_SUPPORTED_GOLD",
            "MIXED_OMISSION_COMMISSION",
            "OMISSION_ONLY"
        ],
        default="COMMISSION_ONLY"
    )

    rows["diagnostic_role"] = "DEVELOPMENT_OOF_ONLY"

    check(
        f"Fold {fold}: empty predictions below threshold",
        (rows.loc[
            empty, "maximum_child_probability"
        ] < THRESHOLD).all()
    )

    requirement_profiles.append(rows)

    save_csv(
        V / f"fold_{fold}"
        / "01_requirement_failure_profiles.csv",
        rows
    )

    # Compare empty, nonempty and structural errors.

    for name, mask in [
        ("ALL", np.ones(expected, dtype=bool)),
        ("EMPTY_CHILD", empty),
        ("NONEMPTY_CHILD", ~empty),
        ("TRAINING_ABSENT_GOLD", absent_slots),
        ("ALL_GOLD_TRAINING_SUPPORTED", ~absent_slots)
    ]:

        support_profiles.append({
            "outer_fold": fold,
            "population": name,
            "records": int(mask.sum()),
            "error_records": int(errors[mask].sum()),

            "error_rate": safe_ratio(
                errors[mask].sum(),
                mask.sum()
            ),

            "gold_child_assignments": int(yc[mask].sum()),

            "omitted_children": int(
                omission[mask].sum()
            ),

            "false_positive_children": int(
                commission[mask].sum()
            ),

            "mean_maximum_child_probability": (
                float(qc[mask].max(axis=1).mean())
                if mask.any() else np.nan
            )
        })

    # Per-label classification and support diagnostics.

    for j, label in enumerate(children):

        truth = yc[:, j]
        predicted = pc[:, j]
        probability = qc[:, j]
        training_prevalence = vc[:, j]

        positives = int(truth.sum())
        emitted = int(predicted.sum())

        tp = int((truth & predicted).sum())
        fn = int((truth & ~predicted).sum())
        fp = int((~truth & predicted).sum())

        ap = (
            float(
                average_precision_score(
                    truth, probability
                )
            )
            if 0 < positives < expected else np.nan
        )

        label_profiles.append({
            "outer_fold": fold,
            "child_label": label,

            "gold_support": positives,
            "predicted_support": emitted,

            "true_positives": tp,
            "false_negatives": fn,
            "false_positives": fp,

            "precision": safe_ratio(tp, tp + fp),
            "recall": safe_ratio(tp, tp + fn),

            "f1": float(
                f1_score(
                    truth,
                    predicted,
                    zero_division=0
                )
            ),

            "average_precision": ap,

            "mean_training_prevalence": float(
                training_prevalence.mean()
            ),

            "training_absent_slots": int(
                (training_prevalence == 0).sum()
            ),

            "training_absent_gold_assignments": int(
                (truth & (training_prevalence == 0)).sum()
            ),

            "mean_positive_probability": (
                float(probability[truth].mean())
                if positives else np.nan
            )
        })

    # Prevalence bands use each slot's corresponding
    # crossfit training prevalence.

    bands = prevalence_band(vc)

    for band in BANDS:

        mask = bands == band

        gold_mask = yc & mask

        gold_count = int(gold_mask.sum())

        true_positive = int(
            (yc & pc & mask).sum()
        )

        band_profiles.append({
            "outer_fold": fold,
            "prevalence_band": band,

            "label_slots": int(mask.sum()),

            "gold_assignments": gold_count,

            "predicted_assignments": int(
                (pc & mask).sum()
            ),

            "true_positives": true_positive,

            "omissions": int(
                (omission & mask).sum()
            ),

            "recall": safe_ratio(
                true_positive, gold_count
            ),

            "mean_gold_probability": (
                float(qc[gold_mask].mean())
                if gold_count else np.nan
            )
        })

    # Crossfit-level performance variation.

    for crossfit in sorted(
        operational["crossfit_fold"].unique()
    ):

        mask = operational[
            "crossfit_fold"
        ].eq(crossfit).to_numpy()

        crossfit_profiles.append({
            "outer_fold": fold,
            "crossfit_fold": int(crossfit),

            "records": int(mask.sum()),

            "child_micro_f1": float(
                f1_score(
                    yc[mask],
                    pc[mask],
                    average="micro",
                    zero_division=0
                )
            ),

            "child_exact_set_error_rate": float(
                errors[mask].mean()
            ),

            "empty_child_prediction_rate": float(
                empty[mask].mean()
            ),

            "training_absent_gold_records": int(
                absent_slots[mask].sum()
            )
        })


# ============================================================
# 4. CROSS-FOLD RECONCILIATION
# ============================================================

folds = pd.DataFrame(fold_profiles)
labels = pd.DataFrame(label_profiles)
support = pd.DataFrame(support_profiles)
bands = pd.DataFrame(band_profiles)
crossfit = pd.DataFrame(crossfit_profiles)

requirements = pd.concat(
    requirement_profiles,
    ignore_index=True
)

check(
    "Complete development population",
    len(requirements) == 2573
    and not requirements.duplicated(
        ["outer_fold", "requirementID"]
    ).any()
)

check(
    "Six parent/child fold profiles",
    len(folds) == 6
)

check(
    "120 child-label fold profiles",
    len(labels) == 120
)

check(
    "Nine crossfit profiles",
    len(crossfit) == 9
    and crossfit["records"].sum() == 2573
)

check(
    "Fifteen prevalence-band profiles",
    len(bands) == 15
)

total_errors = int(
    requirements["child_exact_set_error"].sum()
)

total_empty = int(
    requirements["empty_child_prediction"].sum()
)

structural_slots = int(
    requirements[
        "training_absent_gold_children"
    ].gt(0).sum()
)

total_omissions = int(
    requirements["omitted_children"].sum()
)

absent_omissions = int(
    requirements["training_absent_omissions"].sum()
)

supported_omissions = int(
    requirements["training_supported_omissions"].sum()
)

rare_omissions = int(
    requirements["rare_child_omissions"].sum()
)

check("Previous error count reproduced", total_errors == 2191)

check("Previous empty child count reproduced", total_empty == 2021)

check("Previous structural error count reproduced", structural_slots == 48)

check(
    "All omissions reconciled",
    total_omissions == absent_omissions + supported_omissions
    and labels["false_negatives"].sum() == total_omissions
    and bands["omissions"].sum() == total_omissions
)

check(
    "All gold child assignments reconciled",
    labels["gold_support"].sum()
    == requirements["gold_child_count"].sum()
    == bands["gold_assignments"].sum()
)

check(
    "All predicted child assignments reconciled",
    labels["predicted_support"].sum()
    == requirements["predicted_child_count"].sum()
    == bands["predicted_assignments"].sum()
)

failure_patterns = (
    requirements.groupby(
        ["outer_fold", "error_pattern"],
        as_index=False
    )
    .size()
    .rename(columns={"size": "records"})
)

check(
    "Mutually exclusive failure patterns reconciled",
    failure_patterns["records"].sum() == 2573
)

save_csv(
    T / "01_baseline_fold_performance.csv",
    folds
)

save_csv(
    T / "01_child_label_failure_profiles.csv",
    labels
)

save_csv(
    T / "01_error_support_profiles.csv",
    support
)

save_csv(
    T / "01_training_prevalence_band_profiles.csv",
    bands
)

save_csv(
    T / "01_crossfit_failure_profiles.csv",
    crossfit
)

save_csv(
    T / "01_failure_pattern_distribution.csv",
    failure_patterns
)


# ============================================================
# 5. CONSOLIDATED NUMERICAL DIAGNOSTICS
# ============================================================

summary = {
    "development_slots": len(requirements),

    "exact_set_error_slots": total_errors,

    "empty_child_prediction_slots": total_empty,

    "training_absent_gold_slots": structural_slots,

    "empty_prediction_rate":
        total_empty / len(requirements),

    "total_child_omissions": total_omissions,

    "training_absent_omissions": absent_omissions,

    "training_supported_omissions": supported_omissions,

    "rare_supported_omissions": rare_omissions,

    "structural_omission_fraction":
        absent_omissions / total_omissions,

    "supported_omission_fraction":
        supported_omissions / total_omissions,

    "rare_supported_omission_fraction":
        rare_omissions / total_omissions,

    "total_false_positive_children": int(
        requirements["false_positive_children"].sum()
    ),

    "gold_supported_but_never_emitted_label_fold_pairs": int(
        (
            labels["gold_support"].gt(0)
            & labels["predicted_support"].eq(0)
        ).sum()
    ),

    "diagnostic_scope": "DEVELOPMENT_OOF_ONLY",

    "threshold_changed": False,
    "new_models_trained": False
}

save_json(
    V / "01_baseline_failure_summary.json",
    summary
)


# ============================================================
# 6. DIAGNOSTIC FIGURES
# ============================================================

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False
})

# Figure 1: Child classification failure composition.

pattern_plot = (
    failure_patterns.pivot(
        index="outer_fold",
        columns="error_pattern",
        values="records"
    )
    .fillna(0)
)

pattern_plot = (
    pattern_plot.div(
        pattern_plot.sum(axis=1),
        axis=0
    ) * 100
)

ax = pattern_plot.plot(
    kind="bar",
    stacked=True,
    figsize=(10, 5)
)

ax.set_xlabel("Outer development fold")
ax.set_ylabel("Requirements (%)")
ax.set_title("B02 Child Classification Failure Patterns")

ax.legend(
    bbox_to_anchor=(1.02, 1),
    loc="upper left",
    fontsize=8
)

save_figure("01_child_failure_patterns.png")


# Figure 2: Probability distributions.

plt.figure(figsize=(9, 5))

for value, description in [
    (0, "Nonempty child prediction"),
    (1, "Empty child prediction")
]:

    part = requirements.loc[
        requirements["empty_child_prediction"].eq(value)
    ]

    plt.hist(
        part["maximum_child_probability"],
        bins=np.linspace(0, 1, 31),
        density=True,
        alpha=0.5,
        label=description
    )

plt.axvline(
    THRESHOLD,
    linestyle="--",
    color="black",
    label="Frozen threshold"
)

plt.xlabel("Maximum child probability")
plt.ylabel("Density")
plt.title("Maximum Child Probability Distribution")
plt.legend()

save_figure("01_child_probability_distribution.png")


# Figure 3: Recall by training prevalence band.

band_summary = bands.groupby(
    "prevalence_band",
    as_index=True
).agg({
    "gold_assignments": "sum",
    "true_positives": "sum",
    "omissions": "sum"
}).reindex(BANDS)

band_summary["recall"] = (
    band_summary["true_positives"]
    / band_summary["gold_assignments"].replace(0, np.nan)
)

plt.figure(figsize=(10, 5))

plt.bar(
    ["Absent", "0-1%", "1-5%", "5-10%", ">10%"],
    band_summary["recall"]
)

plt.ylim(0, 1)
plt.xlabel("Crossfit training prevalence")
plt.ylabel("Slot-weighted child recall")
plt.title("Child Recall by Training Label Prevalence")

save_figure("01_child_recall_by_training_prevalence.png")


# Figure 4: Omissions by support status.

plt.figure(figsize=(8, 5))

plt.bar(
    [
        "Training absent",
        "Rare supported",
        "Other supported"
    ],
    [
        absent_omissions,
        rare_omissions,
        supported_omissions - rare_omissions
    ]
)

plt.ylabel("Omitted child assignments")
plt.title("Child Omission Support Decomposition")

save_figure("01_child_omission_decomposition.png")


# Figure 5: Label-level support and F1.

plot_labels = labels.loc[
    labels["gold_support"].gt(0)
].copy()

plt.figure(figsize=(9, 5))

for fold in FOLDS:

    part = plot_labels.loc[
        plot_labels["outer_fold"].eq(fold)
    ]

    plt.scatter(
        part["gold_support"],
        part["f1"],
        alpha=0.65,
        label=f"Fold {fold}"
    )

plt.xscale("log")
plt.ylim(-0.03, 1.03)
plt.xlabel("Development gold label support")
plt.ylabel("Child label F1")
plt.title("Label Support and Classification Performance")
plt.legend()

save_figure("01_label_support_vs_f1.png")


# ============================================================
# 7. METHODOLOGICAL CONTRACT
# ============================================================

save_json(
    C / "01_baseline_failure_diagnostics_contract.json",
    {
        "research_name": "DSHC",
        "primary_classifier": "B02",

        "classification_threshold": THRESHOLD,

        "analysis_scope": "DEVELOPMENT_OOF_ONLY",

        "training_prevalence_source":
            "Corresponding crossfit training population",

        "descriptive_prevalence_bands": BANDS,

        "failure_pattern_priority": [
            "EXACT_MATCH",
            "TRAINING_ABSENT_GOLD",
            "EMPTY_CHILD_SUPPORTED_GOLD",
            "MIXED_OMISSION_COMMISSION",
            "OMISSION_ONLY",
            "COMMISSION_ONLY"
        ],

        "gold_labels_used_for_diagnostics": True,
        "gold_labels_used_as_operational_inputs": False,

        "primary_threshold_changed": False,
        "alternative_threshold_selected": False,
        "primary_classifier_changed": False,

        "prevalence_bands_are_descriptive": True,
        "causal_failure_attribution_performed": False,

        "repeated_slots_treated_as_independent": False,

        "stronger_classifier_selected": False,

        "additional_model_training_performed": False,
        "independent_evaluation_performed": False,

        "formal_hypothesis_testing_authorized": False,
        "reserved_calibration_access_authorized": False,
        "outer_test_execution_authorized": False
    }
)


# ============================================================
# 8. ARTIFACT PRESERVATION
# ============================================================

for relative, expected in VERIFIED.items():

    if sha256(ROOT / relative) != expected:

        raise RuntimeError(
            f"Inherited artifact modified: {relative}"
        )

for relative, expected in inventory.items():

    if sha256(FREEZE / relative) != expected:

        raise RuntimeError(
            f"Frozen artifact modified: {relative}"
        )

check(
    "Frozen release preserved",
    sha256(release_path) == release_hash
)

check("Inherited artifacts preserved", True)

check(
    "Five diagnostic figures generated",
    sum(path.suffix == ".png" for path in SAVED) == 5
)

save_csv(
    T / "01_baseline_failure_validation_checks.csv",
    CHECKS
)


# ============================================================
# 9. COMPACT FINAL REPORT
# ============================================================

child_display = folds.loc[
    folds["level"].eq("CHILD"),
    [
        "outer_fold",
        "micro_f1",
        "macro_f1",
        "exact_set_error_rate",
        "empty_prediction_rate",
        "emitted_labels"
    ]
]

band_display = band_summary[[
    "gold_assignments",
    "omissions",
    "recall"
]]

report = f"""
========================================================================
01 | FINAL BASELINE FAILURE DIAGNOSTICS SUMMARY
========================================================================
Inherited artifacts verified : {len(VERIFIED)}
Frozen artifacts verified    : 422
Development slots            : {len(requirements)}
Exact-set error slots        : {total_errors}
Empty child prediction slots : {total_empty}
Training-absent gold slots   : {structural_slots}
Total child omissions        : {total_omissions}
Training-absent omissions    : {absent_omissions}
Training-supported omissions : {supported_omissions}
Rare supported omissions     : {rare_omissions}
Supported omission percentage: {summary["supported_omission_fraction"] * 100:.2f}%
Gold-positive unpredicted label-fold pairs: {summary["gold_supported_but_never_emitted_label_fold_pairs"]}
Child-label profiles         : {len(labels)}
Crossfit profiles            : {len(crossfit)}
Figures generated            : 5
Validation checks            : {len(CHECKS)}
Failed validation checks     : 0

CHILD CLASSIFICATION PROFILES
{child_display.round(5).to_string(index=False)}

TRAINING PREVALENCE DIAGNOSTICS
{band_display.round(5).to_string()}

RESEARCH STATUS
Baseline failure audit       : COMPLETED
Structural errors            : RECONCILED
Label scarcity diagnostics   : COMPLETED
Primary classifier           : B02 PRESERVED
Classification threshold     : 0.5 PRESERVED
Stronger classifier selected : NO
Additional model training    : NONE
Robustness protocol          : PENDING APPROVAL
Primary hypotheses H1/H2/H3   : UNTESTED
Formal hypothesis testing    : BLOCKED
Reserved calibration access  : BLOCKED
Outer test access            : BLOCKED
Frozen artifacts modified    : NO
"""

report_path = (
    OUT / "reports/01_baseline_failure_diagnostics_report.txt"
)

report_path.write_text(report)

SAVED.append(report_path)

manifest = {
    "research_name": "DSHC",
    "phase": 8,
    "script": "01",

    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),

    "verified_inherited_artifacts": len(VERIFIED),
    "frozen_artifacts_verified": 422,
    "frozen_release_manifest_sha256": release_hash,

    **summary,

    "child_label_profiles": len(labels),
    "crossfit_profiles": len(crossfit),
    "prevalence_band_profiles": len(bands),
    "figures_generated": 5,

    "baseline_failure_audit_completed": True,
    "structural_errors_reconciled": True,
    "label_scarcity_diagnostics_completed": True,

    "primary_classifier_changed": False,
    "primary_threshold_changed": False,

    "stronger_classifier_selected": False,

    "empirical_robustness_training_authorized": False,
    "empirical_robustness_training_performed": False,

    "joint_model_training_performed": False,

    "independent_evaluation_performed": False,
    "empirical_hypotheses_tested": False,

    "formal_hypothesis_testing_authorized": False,
    "reserved_calibration_access_authorized": False,
    "outer_test_execution_authorized": False,

    "frozen_artifacts_modified": False,

    "validation_checks": len(CHECKS),
    "all_validation_checks_passed": True,

    "exported_artifacts": [
        {
            "path": str(path.relative_to(ROOT)),
            "sha256": sha256(path)
        }
        for path in SAVED
    ]
}

save_json(MANIFEST, manifest)

print(report)
