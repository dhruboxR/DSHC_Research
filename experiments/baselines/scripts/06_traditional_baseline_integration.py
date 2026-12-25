from pathlib import Path
from datetime import datetime

import hashlib
import json
import gc

import joblib
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dshc_dataset_loader import FrozenDatasetLoader

# ============================================================
# DSHC RESEARCH
# PHASE 4 | BASELINE IMPLEMENTATION
# 06 | TRADITIONAL BASELINE INTEGRATION
# ============================================================

ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"
WORK = ROOT / "experiments/baselines"
OUT = WORK / "outputs"

TABLES = OUT / "tables"
METRICS = OUT / "metrics"
PREDICTIONS = OUT / "predictions"
VALIDATED = OUT / "validated"
REPORTS = OUT / "reports"
FIGURES = OUT / "figures"

FREEZE = ROOT / "dataset/preparation/outputs/frozen/DSHC_v1"

KEYS = [
    "outer_fold",
    "crossfit_fold",
    "requirementID"
]

METADATA = [
    "projectID",
    "leakage_group"
]

DEFECTS = [
    "non_conformance",
    "non_singularity",
    "ambiguity_cue_present"
]

REPORT = []
CHECKS = []
SAVED = []


def log(message=""):
    print(message, flush=True)
    REPORT.append(str(message))


def sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as handle:

        for block in iter(
            lambda: handle.read(1024 * 1024), b""
        ):
            digest.update(block)

    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def read_csv(path):

    return pd.read_csv(
        path,
        dtype={
            column: str
            for column in KEYS + METADATA
        }
    )


def save_csv(path, data):

    pd.DataFrame(data).to_csv(path, index=False)
    SAVED.append(path)


def save_json(path, data):

    path.write_text(
        json.dumps(data, indent=2, allow_nan=False)
    )

    SAVED.append(path)


def check(name, condition):

    passed = bool(condition)

    CHECKS.append({
        "check": name,
        "status": "PASS" if passed else "FAIL"
    })

    log(f"{name:65s}: {'PASS' if passed else 'FAIL'}")

    if not passed:
        raise RuntimeError(name)


log("=" * 80)
log("DSHC RESEARCH")
log("PHASE 4 | BASELINE IMPLEMENTATION")
log("06 | TRADITIONAL BASELINE INTEGRATION")
log("=" * 80)
log(f"Execution time: {datetime.now().isoformat()}")

# ============================================================
# 1. INHERITED ARTIFACT VERIFICATION
# ============================================================

log("\n1. INHERITED ARTIFACT VERIFICATION")

MANIFEST_FILES = [
    "00_baseline_workspace_initialization_manifest.json",
    "01_frozen_dataset_loader_manifest.json",
    "02_training_preprocessing_manifest.json",
    "03_B01_prevalence_baseline_manifest.json",
    "04_B02_logistic_baseline_manifest.json",
    "05_defect_baselines_manifest.json"
]

manifests = [
    read_json(VALIDATED / name)
    for name in MANIFEST_FILES
]

verified = {}

for manifest in manifests:

    check(
        f"Script {manifest['script']} validation passed",
        manifest["all_validation_checks_passed"]
    )

    for artifact in manifest["exported_artifacts"]:

        relative = artifact["path"]
        expected_hash = artifact["sha256"]

        if sha256(ROOT / relative) != expected_hash:
            raise RuntimeError(
                f"Modified inherited artifact: {relative}"
            )

        if relative in verified:
            assert verified[relative] == expected_hash

        verified[relative] = expected_hash

release_path = FREEZE / "DSHC_v1_release_manifest.json"
release = read_json(release_path)

check(
    "Frozen release manifest unchanged",
    sha256(release_path)
    == manifests[0]["frozen_release_manifest_sha256"]
)

for artifact in release["artifacts"]:

    assert sha256(
        FREEZE / artifact["path"]
    ) == artifact["sha256"]

log(f"Inherited artifacts verified: {len(verified)}")
log(f"Frozen artifacts verified: {len(release['artifacts'])}")

loader = FrozenDatasetLoader()

PARENTS = loader.taxonomy["parent_target_columns"]
CHILDREN = loader.taxonomy["child_target_columns"]
TARGETS = PARENTS + CHILDREN

# ============================================================
# 2. LOAD DEVELOPMENT PREDICTIONS
# ============================================================

log("\n2. LOAD DEVELOPMENT PREDICTIONS")

slots = read_csv(
    FREEZE /
    "dataset/preparation/outputs/splits/"
    "06_primary_oof_prediction_slots.csv"
)

slots = slots[
    KEYS + METADATA
].sort_values(KEYS).reset_index(drop=True)

check(
    "Frozen OOF slot count",
    len(slots) == 2573
)

check(
    "Frozen OOF slots unique",
    not slots.duplicated(KEYS).any()
)

classification = {
    "B01": read_csv(
        PREDICTIONS /
        "03_B01_primary_development_oof_predictions.csv"
    ),

    "B02": read_csv(
        PREDICTIONS /
        "04_B02_primary_development_oof_predictions.csv"
    )
}

classification_gold = {
    "B01": read_csv(
        METRICS /
        "03_B01_primary_development_oof_gold.csv"
    ),

    "B02": read_csv(
        METRICS /
        "04_B02_primary_development_oof_gold.csv"
    )
}

defect_predictions = read_csv(
    PREDICTIONS /
    "05_defect_development_oof_predictions.csv"
)

defect_gold = read_csv(
    METRICS /
    "05_defect_development_oof_gold.csv"
)


def align(frame):

    assert not frame.duplicated(KEYS).any()
    assert len(frame) == len(slots)

    aligned = slots[KEYS].merge(
        frame,
        on=KEYS,
        how="left",
        validate="one_to_one",
        indicator=True
    )

    assert aligned["_merge"].eq("both").all()

    aligned = aligned.drop(columns="_merge")

    for column in METADATA:

        assert aligned[column].equals(
            slots[column]
        ), column

    return aligned


for model_id in classification:

    classification[model_id] = align(
        classification[model_id]
    )

    classification_gold[model_id] = align(
        classification_gold[model_id]
    )

    check(
        f"{model_id}: matched classification OOF slots",
        len(classification[model_id]) == 2573
    )

check(
    "B01 and B02 gold classifications identical",
    classification_gold["B01"][TARGETS].equals(
        classification_gold["B02"][TARGETS]
    )
)

# ============================================================
# 3. CLASSIFICATION PREDICTION CONTRACT
# ============================================================

log("\n3. CLASSIFICATION PREDICTION CONTRACT")

PROB_COLS = [
    f"prob__{target}" for target in TARGETS
]

PRED_COLS = [
    f"pred__{target}" for target in TARGETS
]

MASK_COLS = [
    f"trainable__{target}" for target in TARGETS
]

PREVALENCE_COLS = [
    f"prevalence__{target}" for target in TARGETS
]

for model_id, frame in classification.items():

    p = frame[PROB_COLS].to_numpy(dtype=float)
    pred = frame[PRED_COLS].to_numpy(dtype=int)
    mask = frame[MASK_COLS].to_numpy(dtype=int)
    prevalence = frame[PREVALENCE_COLS].to_numpy(dtype=float)

    check(
        f"{model_id}: valid probability matrix",
        p.shape == (2573, 49)
        and np.isfinite(p).all()
        and np.all((p >= 0) & (p <= 1))
    )

    check(
        f"{model_id}: threshold consistency",
        np.array_equal(
            pred,
            (p >= 0.5).astype(int)
        )
    )

    check(
        f"{model_id}: binary support masks",
        np.isin(mask, [0, 1]).all()
    )

    check(
        f"{model_id}: constant-target fallbacks",
        np.allclose(
            p[mask == 0],
            prevalence[mask == 0]
        )
    )

    check(
        f"{model_id}: gold columns excluded",
        not set(TARGETS).intersection(frame.columns)
    )

check(
    "Matched classifier training-support masks",
    classification["B01"][MASK_COLS].equals(
        classification["B02"][MASK_COLS]
    )
)

check(
    "Matched classifier training prevalence",
    np.allclose(
        classification["B01"][PREVALENCE_COLS],
        classification["B02"][PREVALENCE_COLS]
    )
)

# ============================================================
# 4. DEFECT PREDICTION CONTRACT
# ============================================================

log("\n4. DEFECT PREDICTION CONTRACT")

defect_aligned = {}
defect_gold_aligned = {}

check(
    "Expected defect prediction record count",
    len(defect_predictions) == 23157
)

for target in DEFECTS:

    gold = defect_gold.loc[
        defect_gold["target"].eq(target)
    ].copy()

    defect_gold_aligned[target] = align(gold)

    check(
        f"{target}: valid gold outcomes",
        defect_gold_aligned[target]["gold"]
        .isin([0, 1]).all()
    )

    for model_id in ["D00", "D01", "D02"]:

        subset = defect_predictions.loc[
            defect_predictions["model_id"].eq(model_id)
            & defect_predictions["target"].eq(target)
        ].copy()

        aligned = align(subset)

        p = aligned["probability"].to_numpy(dtype=float)

        check(
            f"{model_id}/{target}: complete valid predictions",
            len(aligned) == 2573
            and np.isfinite(p).all()
            and np.all((p >= 0) & (p <= 1))
        )

        check(
            f"{model_id}/{target}: threshold consistency",
            np.array_equal(
                aligned["prediction"],
                (p >= 0.5).astype(int)
            )
        )

        defect_aligned[(model_id, target)] = aligned

# ============================================================
# 5. REPRODUCE ALL SAVED CROSSFIT MODELS
# ============================================================

log("\n5. SAVED CROSSFIT MODEL REPRODUCTION")

reproduction = []

for outer_fold in [1, 2, 3]:

    for crossfit_fold in [1, 2, 3]:

        context = {
            "outer_fold": outer_fold,
            "stage": "crossfit",
            "crossfit_fold": crossfit_fold
        }

        fit_class = loader.load(
            **context,
            role="crossfit_fit"
        )

        hold_class = loader.load(
            **context,
            role="crossfit_holdout"
        )

        fit_defect = loader.load(
            **context,
            role="crossfit_fit",
            task="defect"
        )

        hold_defect = loader.load(
            **context,
            role="crossfit_holdout",
            task="defect"
        )

        ids = hold_class.metadata["requirementID"]

        assert ids.equals(
            hold_defect.metadata["requirementID"]
        )

        expected_fit_ids = set(
            fit_class.metadata["requirementID"]
        )

        def partition(frame):

            return frame.loc[
                frame["outer_fold"].eq(str(outer_fold))
                & frame["crossfit_fold"].eq(str(crossfit_fold))
            ].set_index("requirementID").loc[ids]

        # Verify B01 directly against training prevalence.

        prevalence = fit_class.targets.mean(axis=0).to_numpy()

        expected_b01 = np.tile(
            prevalence,
            (hold_class.size, 1)
        )

        stored_b01 = partition(
            classification["B01"]
        )[PROB_COLS].to_numpy()

        assert np.allclose(
            expected_b01, stored_b01,
            rtol=0, atol=1e-12
        )

        # Verify B02 serialized classifier.

        b02_path = WORK / "models/B02" / (
            f"04_B02_outer_{outer_fold:02d}_"
            f"crossfit_{crossfit_fold:02d}.joblib"
        )

        model = joblib.load(b02_path)

        assert model.transformer._fit_ids == expected_fit_ids

        p = model.predict_proba(hold_class)

        saved = partition(
            classification["B02"]
        )[PROB_COLS].to_numpy()

        difference = float(np.max(np.abs(p - saved)))

        assert difference <= 1e-10

        reproduction.append({
            "model_id": "B02",
            "target": "hierarchical_classification",
            "outer_fold": outer_fold,
            "crossfit_fold": crossfit_fold,
            "records": hold_class.size,
            "max_absolute_difference": difference,
            "training_boundary_verified": True
        })

        del model

        # Reconcile gold classifications independently.

        saved_gold = partition(
            classification_gold["B02"]
        )[TARGETS].to_numpy(dtype=int)

        assert np.array_equal(
            saved_gold,
            hold_class.targets.to_numpy(dtype=int)
        )

        # Verify all nine defect model/target combinations.

        for model_id in ["D00", "D01", "D02"]:

            for target in DEFECTS:

                path = WORK / "models" / model_id / (
                    f"05_{model_id}_{target}_"
                    f"outer_{outer_fold:02d}_"
                    f"crossfit_{crossfit_fold:02d}.joblib"
                )

                model = joblib.load(path)

                assert model.fit_metadata["requirementID"] == set(
                    fit_defect.metadata["requirementID"]
                )

                p = model.predict_proba(hold_defect)

                saved = partition(
                    defect_aligned[(model_id, target)]
                )["probability"].to_numpy()

                difference = float(
                    np.max(np.abs(p - saved))
                )

                assert difference <= 1e-10

                saved_gold = partition(
                    defect_gold_aligned[target]
                )["gold"].to_numpy(dtype=int)

                assert np.array_equal(
                    saved_gold,
                    hold_defect.targets[target].to_numpy(dtype=int)
                )

                reproduction.append({
                    "model_id": model_id,
                    "target": target,
                    "outer_fold": outer_fold,
                    "crossfit_fold": crossfit_fold,
                    "records": hold_defect.size,
                    "max_absolute_difference": difference,
                    "training_boundary_verified": True
                })

                del model

        check(
            f"Outer {outer_fold}, crossfit {crossfit_fold}: reproduction",
            True
        )

        gc.collect()

reproduction_df = pd.DataFrame(reproduction)

check(
    "All 90 serialized crossfit estimators reproduced",
    len(reproduction_df) == 90
)

# ============================================================
# 6. FINAL DEVELOPMENT MODEL BOUNDARIES
# ============================================================

log("\n6. FINAL DEVELOPMENT MODEL BOUNDARIES")

final_model_records = []

for outer_fold in [1, 2, 3]:

    development = loader.load(
        outer_fold=outer_fold,
        stage="outer",
        role="train"
    )

    expected = set(
        development.metadata["requirementID"]
    )

    path = WORK / "models/B02" / (
        f"04_B02_outer_{outer_fold:02d}_final.joblib"
    )

    model = joblib.load(path)

    assert model.transformer._fit_ids == expected

    final_model_records.append({
        "model_id": "B02",
        "target": "classification",
        "outer_fold": outer_fold,
        "training_records": len(expected),
        "boundary_verified": True
    })

    del model

    for model_id in ["D00", "D01", "D02"]:

        for target in DEFECTS:

            path = WORK / "models" / model_id / (
                f"05_{model_id}_{target}_"
                f"outer_{outer_fold:02d}_final.joblib"
            )

            model = joblib.load(path)

            assert model.fit_metadata["requirementID"] == expected

            final_model_records.append({
                "model_id": model_id,
                "target": target,
                "outer_fold": outer_fold,
                "training_records": len(expected),
                "boundary_verified": True
            })

            del model

    check(
        f"Outer {outer_fold}: final development boundaries",
        True
    )

check(
    "All 30 final development models verified",
    len(final_model_records) == 30
)

# ============================================================
# 7. CONSTRUCT MATCHED DEVELOPMENT INPUTS
# ============================================================

log("\n7. MATCHED DEVELOPMENT PREDICTION CONTRACT")

# Operational probabilities and training-only support
# are stored separately from gold outcomes.

operational = slots.copy()

for model_id, frame in classification.items():

    columns = (
        PROB_COLS + PRED_COLS
        + MASK_COLS + PREVALENCE_COLS
    )

    renamed = frame[columns].add_prefix(
        f"{model_id}__"
    )

    operational = pd.concat(
        [operational, renamed],
        axis=1
    )

for (model_id, target), frame in defect_aligned.items():

    operational[
        f"{model_id}__prob__{target}"
    ] = frame["probability"].to_numpy()

gold = slots.copy()

gold = pd.concat(
    [
        gold,
        classification_gold["B02"][TARGETS]
    ],
    axis=1
)

for target in DEFECTS:

    gold[target] = defect_gold_aligned[
        target
    ]["gold"].to_numpy(dtype=int)

check(
    "Matched operational and gold rows aligned",
    operational[KEYS].equals(gold[KEYS])
)

check(
    "Operational table excludes raw gold targets",
    not set(TARGETS + DEFECTS).intersection(
        operational.columns
    )
)

check(
    "Operational table complete",
    not operational.isna().any().any()
)

check(
    "Gold table complete",
    not gold.isna().any().any()
)

# Save fold-specific files to discourage accidental
# pooling of different outer development populations.

for fold in ["1", "2", "3"]:

    directory = PREDICTIONS / "integrated" / f"fold_{fold}"
    directory.mkdir(parents=True, exist_ok=True)

    gold_directory = METRICS / "integrated" / f"fold_{fold}"
    gold_directory.mkdir(parents=True, exist_ok=True)

    mask = operational["outer_fold"].eq(fold)

    save_csv(
        directory / "06_traditional_operational_predictions.csv",
        operational.loc[mask]
    )

    save_csv(
        gold_directory / "06_traditional_gold_outcomes.csv",
        gold.loc[mask]
    )

log(f"Matched development slots: {len(operational)}")
log(f"Operational table columns: {len(operational.columns)}")
log(f"Gold outcome columns: {len(gold.columns)}")

# ============================================================
# 8. CLASSIFICATION ERROR DIAGNOSTICS
# ============================================================

log("\n8. CLASSIFICATION ERROR DIAGNOSTICS")

diagnostics = slots.copy()

for model_id, frame in classification.items():

    predicted = frame[
        [f"pred__{target}" for target in CHILDREN]
    ].to_numpy(dtype=int)

    actual = gold[CHILDREN].to_numpy(dtype=int)

    diagnostics[f"{model_id}__child_exact_set_error"] = (
        np.any(predicted != actual, axis=1).astype(int)
    )

    diagnostics[f"{model_id}__empty_child"] = (
        predicted.sum(axis=1) == 0
    ).astype(int)

    diagnostics[f"{model_id}__omission"] = (
        np.any(
            (actual == 1) & (predicted == 0),
            axis=1
        ).astype(int)
    )

    diagnostics[f"{model_id}__commission"] = (
        np.any(
            (actual == 0) & (predicted == 1),
            axis=1
        ).astype(int)
    )

summary = diagnostics.groupby(
    "outer_fold"
)[
    [
        column for column in diagnostics
        if column.startswith(("B01__", "B02__"))
    ]
].mean().reset_index()

log(summary.round(4).to_string(index=False))

save_csv(
    METRICS / "06_development_classification_error_diagnostics.csv",
    diagnostics
)

save_csv(
    TABLES / "06_development_error_summary.csv",
    summary
)

# ============================================================
# 9. BASELINE COMPARISON FIGURES
# ============================================================

log("\n9. BASELINE COMPARISON FIGURES")

b01 = read_csv(
    METRICS / "03_B01_primary_development_metrics.csv"
)

b02 = read_csv(
    METRICS / "04_B02_primary_development_metrics.csv"
)

classification_metrics = pd.concat(
    [b01, b02],
    ignore_index=True
)

classification_metrics = classification_metrics.loc[
    classification_metrics["evaluation_scope"].eq(
        "outer_development_oof"
    )
]

def save_figure(fig, filename):

    path = FIGURES / filename

    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    SAVED.append(path)

    log(f"Saved figure: {filename}")


fig, ax = plt.subplots(figsize=(8, 5))

pivot = classification_metrics.pivot(
    index="outer_fold",
    columns="model_id",
    values="child_micro_f1"
)

pivot.plot.bar(ax=ax, rot=0)

ax.set_title("Development Child Classification Performance")
ax.set_ylabel("Child micro-F1")
ax.set_xlabel("Outer development fold")
ax.set_ylim(0, 1)
ax.legend(title="Classifier")
ax.grid(axis="y", alpha=0.2)

save_figure(
    fig,
    "06_classification_baseline_child_micro_f1.png"
)

fig, ax = plt.subplots(figsize=(8, 5))

pivot = classification_metrics.pivot(
    index="outer_fold",
    columns="model_id",
    values="empty_child_prediction_rate"
)

pivot.plot.bar(ax=ax, rot=0)

ax.set_title("Development Empty Child Predictions")
ax.set_ylabel("Proportion")
ax.set_xlabel("Outer development fold")
ax.set_ylim(0, 1.05)
ax.legend(title="Classifier")
ax.grid(axis="y", alpha=0.2)

save_figure(
    fig,
    "06_classification_empty_child_predictions.png"
)

defect_metrics = pd.read_csv(
    METRICS / "05_defect_mean_development_metrics.csv"
)

fig, ax = plt.subplots(figsize=(10, 5))

pivot = defect_metrics.pivot(
    index="target",
    columns="model_id",
    values="average_precision"
).loc[DEFECTS]

pivot.index = [
    "Non-conformance",
    "Non-singularity",
    "Ambiguity cues"
]

pivot.plot.bar(ax=ax, rot=0)

ax.set_title("Mean Development Defect Prediction AP")
ax.set_ylabel("Average precision")
ax.set_xlabel("Specification defect")
ax.set_ylim(0, 1.05)
ax.legend(title="Model")
ax.grid(axis="y", alpha=0.2)

save_figure(
    fig,
    "06_defect_baseline_average_precision.png"
)

fig, ax = plt.subplots(figsize=(10, 5))

pivot = defect_metrics.pivot(
    index="target",
    columns="model_id",
    values="auroc"
).loc[DEFECTS]

pivot.index = [
    "Non-conformance",
    "Non-singularity",
    "Ambiguity cues"
]

pivot.plot.bar(ax=ax, rot=0)

ax.axhline(
    0.5, linestyle="--",
    color="gray", linewidth=1
)

ax.set_title("Mean Development Defect Prediction AUROC")
ax.set_ylabel("AUROC")
ax.set_xlabel("Specification defect")
ax.set_ylim(0, 1.05)
ax.legend(title="Model")
ax.grid(axis="y", alpha=0.2)

save_figure(
    fig,
    "06_defect_baseline_auroc.png"
)

# ============================================================
# 10. BASELINE INTEGRATION POLICY
# ============================================================

log("\n10. BASELINE INTEGRATION POLICY")

policy = {
    "research_name": "DSHC",
    "phase": 4,
    "frozen_release": "DSHC_v1",

    "classification_baselines": ["B01", "B02"],
    "defect_baselines": ["D00", "D01", "D02"],
    "defect_targets": DEFECTS,

    "primary_defect": "non_conformance",

    "development_oof_slots": 2573,

    "operational_gold_separation": True,

    "outer_fold_specific_meta_model_fitting_required": True,

    "pooling_outer_development_folds_for_meta_training": False,

    "crossfit_model_predictions_used": True,

    "final_development_models_verified": True,

    "defect_model_selected_for_primary_experiment": False,

    "transformer_candidate_evaluated": False,

    "uncertainty_feature_computation_completed": False,

    "error_estimator_training_performed": False,

    "outer_test_predictions_generated": False,

    "reserved_calibration_predictions_generated": False,

    "development_results_are_final_research_results": False,

    "empirical_hypotheses_tested": False
}

save_json(
    WORK / "configs/06_traditional_integration_policy.json",
    policy
)

# ============================================================
# 11. FINAL ARTIFACT PRESERVATION
# ============================================================

log("\n11. FINAL ARTIFACT PRESERVATION")

for relative, expected_hash in verified.items():

    assert sha256(ROOT / relative) == expected_hash

check(
    "Inherited baseline artifacts preserved",
    True
)

for artifact in release["artifacts"]:

    assert sha256(
        FREEZE / artifact["path"]
    ) == artifact["sha256"]

check(
    "All 422 frozen artifacts preserved",
    len(release["artifacts"]) == 422
)

check(
    "Frozen release manifest preserved",
    sha256(release_path)
    == manifests[0]["frozen_release_manifest_sha256"]
)

# ============================================================
# 12. SAVE VALIDATION OUTPUTS
# ============================================================

save_csv(
    TABLES / "06_crossfit_model_reproduction.csv",
    reproduction_df
)

save_csv(
    TABLES / "06_final_model_boundary_validation.csv",
    final_model_records
)

save_csv(
    TABLES / "06_traditional_integration_validation_tests.csv",
    CHECKS
)

manifest = {
    "research_name": "DSHC",
    "phase": 4,
    "script": "06",

    "created_at": datetime.now().isoformat(),

    "source_dataset_sha256":
        manifests[0]["source_dataset_sha256"],

    "frozen_inventory_sha256":
        release["inventory_sha256"],

    "verified_inherited_artifacts": len(verified),
    "frozen_artifacts_verified": 422,

    "traditional_classification_baselines": 2,
    "traditional_defect_baselines": 3,

    "matched_development_oof_slots": len(operational),

    "serialized_crossfit_estimators_reproduced":
        len(reproduction_df),

    "final_development_models_verified":
        len(final_model_records),

    "operational_prediction_columns":
        len(operational.columns),

    "gold_outcome_columns": len(gold.columns),

    "figures_generated": 4,

    "validation_checks": len(CHECKS),

    "all_validation_checks_passed": all(
        item["status"] == "PASS"
        for item in CHECKS
    ),

    "traditional_baseline_integration_completed": True,

    "matched_development_prediction_contract_validated": True,

    "gold_outcomes_separated": True,

    "uncertainty_features_computed": False,
    "error_estimators_trained": False,
    "transformer_training_performed": False,

    "outer_test_predictions_generated": False,
    "outer_test_execution_authorized": False,

    "calibration_predictions_generated": False,

    "empirical_hypotheses_tested": False,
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
    VALIDATED / "06_traditional_baseline_integration_manifest.json",
    manifest
)

# ============================================================
# 13. FINAL SUMMARY
# ============================================================

log("\n" + "=" * 80)
log("06 | FINAL TRADITIONAL BASELINE INTEGRATION SUMMARY")
log("=" * 80)

log(f"Inherited artifacts verified    : {len(verified)}")
log("Frozen artifacts verified       : 422")
log("Classification baselines        : 2")
log("Defect baselines                : 3")
log(f"Matched development OOF slots   : {len(operational)}")
log(f"Crossfit estimators reproduced  : {len(reproduction_df)}")
log(f"Final models verified           : {len(final_model_records)}")
log("Figures generated               : 4")
log(f"Validation checks               : {len(CHECKS)}")
log("Failed validation checks        : 0")

log("\nRESEARCH STATUS")

log("Traditional baseline integration : COMPLETED")
log("Prediction reproducibility       : PASS")
log("Final model training boundaries  : PASS")
log("Matched prediction contract      : VALIDATED")
log("Gold outcome separation          : PASS")
log("Transformer feasibility          : PENDING")
log("Error-estimator training         : NOT STARTED")
log("Reserved calibration access      : BLOCKED")
log("Outer test access                : BLOCKED")
log("Frozen artifacts modified        : NO")
log("Research hypotheses tested       : NO")

log("\nSAVED OUTPUTS")

for path in SAVED:

    log(str(path.relative_to(ROOT)))

log("\n" + "=" * 80)
log("06 | TRADITIONAL BASELINE INTEGRATION COMPLETED")
log("=" * 80)

(
    REPORTS /
    "06_traditional_baseline_integration_report.txt"
).write_text(
    "\n".join(REPORT) + "\n"
)
