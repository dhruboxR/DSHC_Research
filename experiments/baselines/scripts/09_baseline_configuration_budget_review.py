from pathlib import Path
from datetime import datetime
import hashlib
import json
import math

import numpy as np
import pandas as pd

from dshc_dataset_loader import FrozenDatasetLoader


ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"
WORK = ROOT / "experiments/baselines"
OUT = WORK / "outputs"

FREEZE = ROOT / "dataset/preparation/outputs/frozen/DSHC_v1"

TABLES = OUT / "tables"
METRICS = OUT / "metrics"
VALIDATED = OUT / "validated"
REPORTS = OUT / "reports"
CONFIGS = WORK / "configs"

REPORT = []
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


def save_json(path, data):

    path.write_text(
        json.dumps(data, indent=2, allow_nan=False)
    )

    SAVED.append(path)


def save_csv(path, data):

    pd.DataFrame(data).to_csv(path, index=False)
    SAVED.append(path)


log("=" * 78)
log("DSHC RESEARCH")
log("PHASE 4 | BASELINE IMPLEMENTATION")
log("09 | BASELINE CONFIGURATION AND BUDGET REVIEW")
log("=" * 78)

log(f"Execution time: {datetime.now().isoformat()}")

# ============================================================
# 1. INHERITED ARTIFACT VERIFICATION
# ============================================================

log("\n1. INHERITED ARTIFACT VERIFICATION")

verified = {}
completed_scripts = set()

for path in sorted(VALIDATED.glob("*manifest.json")):

    if path.name.startswith("09_"):
        continue

    manifest = read_json(path)

    if "exported_artifacts" not in manifest:
        continue

    assert manifest["all_validation_checks_passed"]

    completed_scripts.add(str(manifest["script"]))

    for artifact in manifest["exported_artifacts"]:

        relative = artifact["path"]

        assert sha256(
            ROOT / relative
        ) == artifact["sha256"], relative

        verified[relative] = artifact["sha256"]

required_scripts = {
    "00", "01", "02", "03", "04",
    "05", "06", "07", "08",
    "08A", "08B", "08C", "08D"
}

assert required_scripts <= completed_scripts

release_path = FREEZE / "DSHC_v1_release_manifest.json"
release = read_json(release_path)

release_hash = sha256(release_path)

initialization = read_json(
    VALIDATED /
    "00_baseline_workspace_initialization_manifest.json"
)

assert (
    release_hash ==
    initialization["frozen_release_manifest_sha256"]
)

for artifact in release["artifacts"]:

    assert sha256(
        FREEZE / artifact["path"]
    ) == artifact["sha256"]

log(f"Completed scripts verified: {len(required_scripts)}")
log(f"Inherited artifacts verified: {len(verified)}")
log(f"Frozen artifacts verified: {len(release['artifacts'])}")

# ============================================================
# 2. CONSOLIDATE CLASSIFICATION EVIDENCE
# ============================================================

log("\n2. CLASSIFICATION BASELINE EVIDENCE")

classification = []

for script, model in [
    ("03", "B01"),
    ("04", "B02")
]:

    frame = pd.read_csv(
        METRICS /
        f"{script}_{model}_primary_development_metrics.csv"
    )

    frame = frame.loc[
        frame["evaluation_scope"].eq(
            "outer_development_oof"
        )
    ]

    assert len(frame) == 3
    assert frame["records"].sum() == 2573

    classification.append({
        "model_id": model,
        "evaluation_scope": "Complete development OOF",
        "evaluated_slots": int(frame["records"].sum()),
        "evaluated_folds": 3,
        "mean_parent_micro_f1":
            float(frame["parent_micro_f1"].mean()),
        "mean_child_micro_f1":
            float(frame["child_micro_f1"].mean()),
        "mean_child_macro_f1":
            float(frame["child_macro_f1"].mean()),
        "mean_exact_set_error":
            float(frame["child_exact_set_error_rate"].mean()),
        "mean_empty_prediction_rate":
            float(frame["empty_child_prediction_rate"].mean()),
        "eligible_for_full_development_integration": True
    })

nested = pd.read_csv(
    METRICS / "08D_mean_nested_comparison.csv"
)

for candidate in ["B03", "B03_W1", "B03_W2"]:

    row = nested.loc[
        nested["candidate"].eq(candidate)
    ].iloc[0]

    classification.append({
        "model_id": candidate,
        "evaluation_scope": "Exploratory nested pilot",
        "evaluated_slots": 600,
        "evaluated_folds": 3,
        "mean_parent_micro_f1":
            float(row["parent_micro_f1"]),
        "mean_child_micro_f1":
            float(row["child_micro_f1"]),
        "mean_child_macro_f1":
            float(row["child_macro_f1"]),
        "mean_exact_set_error":
            float(row["child_exact_set_error_rate"]),
        "mean_empty_prediction_rate":
            float(row["empty_child_prediction_rate"]),
        "eligible_for_full_development_integration": False
    })

classification_df = pd.DataFrame(classification)

log(classification_df.round(4).to_string(index=False))

log(
    "\nDifferent evaluation scopes must not be interpreted "
    "as a direct model ranking."
)

save_csv(
    TABLES / "09_classification_evidence_register.csv",
    classification_df
)

# ============================================================
# 3. DEFECT PREDICTION EVIDENCE
# ============================================================

log("\n3. DEFECT PREDICTION EVIDENCE")

defect = pd.read_csv(
    METRICS / "05_defect_mean_development_metrics.csv"
)

defect["research_role"] = defect["target"].map({
    "non_conformance": "PRIMARY",
    "non_singularity": "SECONDARY_CONDITIONAL",
    "ambiguity_cue_present": "EXPLORATORY"
})

log(defect.round(4).to_string(index=False))

save_csv(
    TABLES / "09_defect_evidence_register.csv",
    defect
)

# ============================================================
# 4. TRANSFORMER LIMITATION REVIEW
# ============================================================

log("\n4. TRANSFORMER LIMITATION REVIEW")

diversity = pd.read_csv(
    TABLES / "08D_label_diversity_diagnostics.csv"
)

w2 = diversity.loc[
    diversity["candidate"].eq("B03_W2")
].copy()

assert len(w2) == 3

w2["predicted_category_fraction"] = (
    w2["predicted_active_child_labels"]
    / w2["gold_active_child_labels"]
)

log(
    w2[[
        "tuning_fold",
        "gold_active_child_labels",
        "predicted_active_child_labels",
        "predicted_category_fraction",
        "dominant_predicted_label",
        "dominant_label_prediction_share"
    ]].round(4).to_string(index=False)
)

save_csv(
    TABLES / "09_transformer_category_concentration.csv",
    w2
)

limitations = [
    {
        "model": "B03",
        "issue": "Prediction collapse",
        "evidence": "All final nested child predictions empty",
        "status": "UNRESOLVED"
    },
    {
        "model": "B03_W1",
        "issue": "Persistent prediction collapse",
        "evidence": "Mean empty rate approximately 96.28%",
        "status": "UNRESOLVED"
    },
    {
        "model": "B03_W2",
        "issue": "Category concentration",
        "evidence": "Only 2-3 child categories emitted per fold",
        "status": "UNRESOLVED"
    },
    {
        "model": "B03_W2",
        "issue": "Probability interpretation",
        "evidence": "Weighted BCE scores not validated as probabilities",
        "status": "UNRESOLVED"
    },
    {
        "model": "B02",
        "issue": "Frequent label omission",
        "evidence": "High empty prediction rates across development folds",
        "status": "DOCUMENTED"
    },
    {
        "model": "B02",
        "issue": "Hyperparameter search boundary",
        "evidence": "C=10 selected in all 12 configurations",
        "status": "DOCUMENTED"
    },
    {
        "model": "ALL",
        "issue": "Development-only evidence",
        "evidence": "Independent outer test evaluation not executed",
        "status": "DOCUMENTED"
    }
]

save_csv(
    TABLES / "09_baseline_limitation_register.csv",
    limitations
)

# ============================================================
# 5. PARTITION-ADJUSTED COMPUTATIONAL BUDGET
# ============================================================

log("\n5. PARTITION-ADJUSTED COMPUTATIONAL BUDGET")

loader = FrozenDatasetLoader()

pilot = read_json(
    VALIDATED /
    "08_transformer_pilot_resource_estimate.json"
)

EPOCHS = 5
BATCH_SIZE = 8
ACCUMULATION = 2

training_seconds_per_batch = (
    pilot["pilot_training_seconds"]
    / (
        EPOCHS
        * math.ceil(
            pilot["pilot_training_records"] / BATCH_SIZE
        )
    )
)

evaluation_seconds_per_batch = (
    pilot["pilot_evaluation_seconds"]
    / (
        EPOCHS
        * math.ceil(
            pilot["pilot_validation_records"] / BATCH_SIZE
        )
    )
)

jobs = []


def register_job(
    fit,
    validation_records,
    purpose,
    repetitions
):

    fit.require_fit()

    batches = math.ceil(fit.size / BATCH_SIZE)

    steps = (
        math.ceil(batches / ACCUMULATION)
        * EPOCHS
    )

    training_seconds = (
        batches
        * EPOCHS
        * training_seconds_per_batch
    )

    evaluation_seconds = (
        math.ceil(validation_records / BATCH_SIZE)
        * EPOCHS
        * evaluation_seconds_per_batch
    )

    jobs.append({
        "outer_fold": fit.outer_fold,
        "crossfit_fold": fit.crossfit_fold,
        "tuning_fold": fit.tuning_fold,
        "purpose": purpose,
        "training_records": fit.size,
        "validation_records": validation_records,
        "candidate_repetitions": repetitions,
        "optimizer_steps_per_job": steps,
        "estimated_training_seconds_per_job":
            training_seconds,
        "estimated_evaluation_seconds_per_job":
            evaluation_seconds,
        "estimated_total_seconds": repetitions * (
            training_seconds + evaluation_seconds
        )
    })


for outer in [1, 2, 3]:

    for crossfit in [1, 2, 3]:

        for tuning in [1, 2, 3]:

            context = {
                "outer_fold": outer,
                "crossfit_fold": crossfit,
                "tuning_fold": tuning,
                "stage": "nested_tuning"
            }

            fit = loader.load(
                **context,
                role="tuning_fit"
            )

            validation = loader.load(
                **context,
                role="tuning_validation"
            )

            register_job(
                fit,
                validation.size,
                "nested_tuning",
                3
            )

        fit = loader.load(
            outer_fold=outer,
            crossfit_fold=crossfit,
            stage="crossfit",
            role="crossfit_fit"
        )

        holdout = loader.load(
            outer_fold=outer,
            crossfit_fold=crossfit,
            stage="crossfit",
            role="crossfit_holdout"
        )

        register_job(
            fit,
            holdout.size,
            "crossfit_refit",
            1
        )

    for tuning in [1, 2, 3]:

        context = {
            "outer_fold": outer,
            "tuning_fold": tuning,
            "stage": "final_refit_tuning"
        }

        fit = loader.load(
            **context,
            role="refit_tuning_fit"
        )

        validation = loader.load(
            **context,
            role="refit_tuning_validation"
        )

        register_job(
            fit,
            validation.size,
            "final_refit_tuning",
            3
        )

    fit = loader.load(
        outer_fold=outer,
        stage="outer",
        role="train"
    )

    register_job(
        fit,
        0,
        "final_development_refit",
        1
    )

budget_df = pd.DataFrame(jobs)

assert len(budget_df) == 48

classifier_jobs = int(
    budget_df["candidate_repetitions"].sum()
)

assert classifier_jobs == 120

classifier_hours = float(
    budget_df["estimated_total_seconds"].sum()
    / 3600
)

# One classifier and three independent defect models.
# Defect training costs are approximated by classifier costs.

total_transformer_jobs = classifier_jobs * 4

budget_summary = {
    "classification_training_jobs_per_seed":
        classifier_jobs,

    "classification_estimated_hours_per_seed":
        classifier_hours,

    "defect_training_jobs_per_seed":
        classifier_jobs * 3,

    "total_transformer_jobs_per_seed":
        total_transformer_jobs,

    "approximate_total_hours_per_seed":
        classifier_hours * 4,

    "total_transformer_jobs_three_seeds":
        total_transformer_jobs * 3,

    "approximate_total_hours_three_seeds":
        classifier_hours * 12,

    "planning_hours_per_seed_with_30pct_margin":
        classifier_hours * 4 * 1.3,

    "planning_hours_three_seeds_with_30pct_margin":
        classifier_hours * 12 * 1.3,

    "estimate_excludes_additional_weighted_variants": True,

    "estimate_excludes_alternative_defect_population": True,

    "defect_costs_independently_benchmarked": False,

    "full_transformer_budget_authorized": False
}

for key, value in budget_summary.items():

    log(f"{key}: {value}")

save_csv(
    TABLES / "09_partition_adjusted_transformer_budget.csv",
    budget_df
)

save_json(
    VALIDATED / "09_transformer_budget_assessment.json",
    budget_summary
)

# ============================================================
# 6. PROPOSED PRIMARY BASELINE DECISION
# ============================================================

log("\n6. PROPOSED PRIMARY BASELINE DECISION")

model_decisions = [
    {
        "model_id": "B01",
        "proposed_role": "Prevalence comparator",
        "status": "RETAIN"
    },
    {
        "model_id": "B02",
        "proposed_role": "Primary classification fallback",
        "status": "PROPOSED"
    },
    {
        "model_id": "B03",
        "proposed_role": "Original transformer feasibility evidence",
        "status": "PRESERVE"
    },
    {
        "model_id": "B03_W1",
        "proposed_role": "Exploratory imbalance experiment",
        "status": "PRESERVE"
    },
    {
        "model_id": "B03_W2",
        "proposed_role": "Optional transformer extension",
        "status": "DEFER"
    },
    {
        "model_id": "B04",
        "proposed_role": "Transformer hierarchy-closure comparator",
        "status": "DEFER"
    },
    {
        "model_id": "D00",
        "proposed_role": "Defect prevalence comparator",
        "status": "RETAIN"
    },
    {
        "model_id": "D01",
        "proposed_role": "Linguistic defect comparator",
        "status": "RETAIN"
    },
    {
        "model_id": "D02",
        "proposed_role": "Primary non-conformance predictor",
        "status": "PROPOSED"
    },
    {
        "model_id": "D03",
        "proposed_role": "Transformer defect prediction",
        "status": "DEFER"
    }
]

log(pd.DataFrame(model_decisions).to_string(index=False))

save_csv(
    TABLES / "09_proposed_baseline_decisions.csv",
    model_decisions
)

proposal = {
    "research_name": "DSHC",
    "phase": 4,
    "script": "09",

    "status": "PROPOSED_NOT_APPROVED",

    "proposed_primary_classifier": "B02",

    "proposed_primary_defect_model": "D02",

    "primary_defect": "non_conformance",

    "original_transformer_protocol_preserved": True,

    "transformer_extension_deferred": True,

    "decision_basis": [
        "Complete reproducible traditional development OOF",
        "Unweighted transformer prediction collapse",
        "Weighted transformer category concentration",
        "Unresolved weighted probability interpretation",
        "Research contribution prioritizes reliability "
        "and selective hierarchical prediction"
    ],

    "research_question_changes": False,
    "dataset_changes": False,
    "partition_changes": False,
    "classification_threshold_changes": False,
    "primary_error_comparison_changes": False,
    "primary_selective_comparison_changes": False,

    "requires_explicit_researcher_approval": True,

    "primary_model_selection_approved": False,
    "protocol_amendment_approved": False,

    "full_transformer_budget_authorized": False,

    "reserved_calibration_access_authorized": False,

    "outer_test_execution_authorized": False
}

save_json(
    CONFIGS / "09_primary_baseline_decision_proposal.json",
    proposal
)

# ============================================================
# 7. REMAINING IMPLEMENTATION REQUIREMENTS
# ============================================================

log("\n7. REMAINING IMPLEMENTATION REQUIREMENTS")

requirements = [
    ("R01", "Explicit primary baseline approval"),
    ("R02", "Operational uncertainty feature implementation"),
    ("R03", "Training-only linguistic control reconciliation"),
    ("R04", "Matched E03 and E04 feature matrices"),
    ("R05", "Adjusted defect-error association implementation"),
    ("R06", "Error estimator development fitting"),
    ("R07", "Selective action-risk estimator implementation"),
    ("R08", "Common-range AURC evaluation"),
    ("R09", "OOF versus final-refit score shift assessment"),
    ("R10", "Calibration and test execution authorization"),
    ("R11", "Final statistical inference integration"),
    ("R12", "Alternative defect population sensitivity")
]

save_csv(
    TABLES / "09_remaining_implementation_requirements.csv",
    [
        {
            "requirement_id": identifier,
            "requirement": description,
            "status": "PENDING"
        }
        for identifier, description in requirements
    ]
)

# ============================================================
# 8. FINAL PRESERVATION
# ============================================================

log("\n8. ARTIFACT PRESERVATION")

for relative, expected in verified.items():

    assert sha256(ROOT / relative) == expected

for artifact in release["artifacts"]:

    assert sha256(
        FREEZE / artifact["path"]
    ) == artifact["sha256"]

assert sha256(release_path) == release_hash

log("Inherited artifacts preserved: PASS")
log("Frozen artifacts preserved: PASS")

# ============================================================
# 9. FINAL MANIFEST
# ============================================================

save_json(
    VALIDATED /
    "09_baseline_configuration_budget_review_manifest.json",
    {
        "research_name": "DSHC",
        "phase": 4,
        "script": "09",

        "verified_inherited_artifacts": len(verified),
        "frozen_artifacts_verified": 422,

        "completed_scripts_verified": len(required_scripts),

        "classification_evidence_consolidated": True,
        "defect_evidence_consolidated": True,

        "partition_adjusted_budget_completed": True,

        "primary_baseline_decision_proposed": True,

        "proposed_primary_classifier": "B02",
        "proposed_primary_defect_model": "D02",

        "primary_baseline_decision_approved": False,
        "protocol_amendment_approved": False,

        "all_validation_checks_passed": True,

        "model_training_performed": False,
        "full_transformer_budget_authorized": False,

        "reserved_calibration_access_authorized": False,
        "outer_test_execution_authorized": False,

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
)

log("\n" + "=" * 78)
log("09 | FINAL BASELINE CONFIGURATION REVIEW")
log("=" * 78)

log(f"Completed scripts verified     : {len(required_scripts)}")
log(f"Inherited artifacts verified   : {len(verified)}")
log("Frozen artifacts verified      : 422")
log("Proposed primary classifier    : B02")
log("Proposed primary defect model  : D02")
log("Primary defect                 : NON-CONFORMANCE")

log(
    f"Estimated transformer jobs     : "
    f"{total_transformer_jobs} per seed"
)

log(
    f"Estimated hours per seed       : "
    f"{classifier_hours * 4:.3f}"
)

log("\nRESEARCH STATUS")

log("Baseline decision review       : COMPLETED")
log("Primary baseline approval      : PENDING")
log("Protocol amendment             : PROPOSED")
log("Additional training            : NO")
log("Full transformer budget        : NOT APPROVED")
log("Reserved calibration access    : BLOCKED")
log("Outer test access              : BLOCKED")
log("Frozen artifacts modified      : NO")

log("\nSAVED OUTPUTS")

for path in SAVED:
    log(str(path.relative_to(ROOT)))

(
    REPORTS /
    "09_baseline_configuration_budget_review_report.txt"
).write_text("\n".join(REPORT) + "\n")

log("\n09 | BASELINE CONFIGURATION REVIEW COMPLETED")
