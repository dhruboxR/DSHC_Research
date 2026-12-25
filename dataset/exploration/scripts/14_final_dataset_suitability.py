from pathlib import Path
from datetime import datetime
from collections import Counter
import hashlib
import json
import re

import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

# ============================================================
# 14 | FINAL DATASET SUITABILITY ASSESSMENT
# ============================================================

ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"
OUTPUT = ROOT / "dataset/exploration/outputs"

DATASET = OUTPUT / "validated/Promise++_utf8_candidate.csv"
MANIFEST = OUTPUT / "validated/01C_dataset_provenance_manifest.json"

REPORT_DIR = OUTPUT / "reports"
TABLE_DIR = OUTPUT / "tables"
FIGURE_DIR = OUTPUT / "figures"
VALIDATED_DIR = OUTPUT / "validated"

for directory in [
    REPORT_DIR,
    TABLE_DIR,
    FIGURE_DIR,
    VALIDATED_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)

REPORT = []
SAVED = []

RESEARCH_QUESTIONS = {
    "RQ1": (
        "How are specification quality defects associated "
        "with hierarchical requirements classification "
        "errors across unseen projects?"
    ),
    "RQ2": (
        "Do predicted specification defect signals improve "
        "classification error detection beyond conventional "
        "uncertainty measures?"
    ),
    "RQ3": (
        "Can defect-informed selective hierarchical "
        "prediction reduce classification risk while "
        "preserving coverage and specificity?"
    ),
    "RQ4": (
        "Does joint learning of requirement classification "
        "and quality assessment improve performance "
        "compared with independent learning?"
    )
}

EXPECTED_REPORTS = [
    "00",
    "01A",
    "01B",
    "01C",
    "02",
    "03",
    "04",
    "05",
    "06",
    "07",
    "07B",
    "08",
    "09",
    "10",
    "11",
    "12",
    "13"
]

QUALITY_COLUMNS = [
    "isConforming",
    "isAtomic",
    "isAmbiguous"
]


def log(message=""):
    print(message)
    REPORT.append(str(message))


def read_csv(path):

    return pd.read_csv(
        path,
        encoding="utf-8",
        dtype=str,
        keep_default_na=False,
        na_filter=False
    )


def read_table(filename):
    return read_csv(TABLE_DIR / filename)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pct(n, total):
    return 100 * n / total if total else np.nan


def split_labels(value):

    return frozenset(
        token.strip()
        for token in value.split(";")
        if token.strip()
    )


def save_table(filename, data):

    path = TABLE_DIR / filename

    if not isinstance(data, pd.DataFrame):
        data = pd.DataFrame(data)

    data.to_csv(
        path,
        index=False,
        encoding="utf-8"
    )

    SAVED.append(path)


def save_figure(fig, filename):

    path = FIGURE_DIR / filename

    fig.tight_layout()

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    SAVED.append(path)


log("=" * 80)
log("14 | FINAL DATASET SUITABILITY ASSESSMENT")
log("=" * 80)

log(f"Execution time: {datetime.now().isoformat()}")

# ============================================================
# 1. DATASET INTEGRITY
# ============================================================

log("\n1. DATASET INTEGRITY")
log("-" * 80)

manifest = json.loads(
    MANIFEST.read_text(encoding="utf-8")
)

actual_hash = sha256(DATASET)

if actual_hash != manifest["candidate_sha256"]:
    raise ValueError("Dataset checksum verification failed.")

df = read_csv(DATASET)

assert len(df) == 3650
assert df["requirementID"].is_unique
assert df["projectID"].nunique() == 88
assert df["requirementText"].str.strip().ne("").all()

log(f"Dataset: {DATASET.name}")
log(f"Records: {len(df)}")
log(f"Projects: {df['projectID'].nunique()}")
log(f"SHA-256: {actual_hash}")
log("Dataset integrity: PASS")

# ============================================================
# 2. AUDIT COMPLETION INVENTORY
# ============================================================

log("\n2. PHASE 2 AUDIT COMPLETION")
log("-" * 80)

audit_inventory = []

for script_id in EXPECTED_REPORTS:

    matches = sorted(
        REPORT_DIR.glob(f"{script_id}_*.txt")
    )

    status = (
        "AVAILABLE"
        if matches else "MISSING"
    )

    audit_inventory.append({
        "script_id": script_id,
        "status": status,
        "matching_reports": len(matches),
        "report_files": "; ".join(
            path.name for path in matches
        )
    })

    log(f"{script_id:4s} | {status}")

    for path in matches:

        log(f"       {path.name}")

audit_df = pd.DataFrame(audit_inventory)

audit_available = int(
    audit_df["status"].eq("AVAILABLE").sum()
)

log(
    f"\nPrevious reports available: "
    f"{audit_available}/{len(EXPECTED_REPORTS)}"
)

if audit_available != len(EXPECTED_REPORTS):

    log(
        "REVIEW: Missing reports must be reconciled "
        "before Phase 2 is formally closed."
    )

# ============================================================
# 3. FINAL DATASET PROFILE
# ============================================================

log("\n3. FINAL DATASET PROFILE")
log("-" * 80)

df["quality_assessed"] = df[
    QUALITY_COLUMNS
].isin(["0", "1"]).all(axis=1)

df["pilot"] = df["pilotFlag"].eq("1")

df["product_quality"] = (
    df["subCharacteristic"].str.strip().ne("")
)

df["quality_bearing"] = (
    df["hasQualityProperty"].eq("1")
)

df["non_requirement"] = (
    df["requirementType"].eq("NRQ")
)

df["parent_labels"] = (
    df["characteristic"].apply(split_labels)
)

df["child_labels"] = (
    df["subCharacteristic"].apply(split_labels)
)

df["quality_in_use"] = df["parent_labels"].apply(
    lambda labels: "Quality-in-use" in labels
)

df["word_count"] = (
    df["requirementText"].str.split().str.len()
)

POPULATIONS = {
    "all_entries": pd.Series(True, index=df.index),

    "quality_assessed":
        df["quality_assessed"],

    "quality_assessed_nonpilot":
        df["quality_assessed"] & ~df["pilot"],

    "quality_bearing":
        df["quality_bearing"],

    "product_quality":
        df["product_quality"],

    "product_quality_nonpilot": (
        df["quality_assessed"]
        & df["product_quality"]
        & ~df["pilot"]
    )
}

population_results = []

for name, mask in POPULATIONS.items():

    subset = df.loc[mask]

    parents = set().union(
        *subset["parent_labels"]
    )

    children = set().union(
        *subset["child_labels"]
    )

    population_results.append({
        "population": name,
        "records": len(subset),
        "projects": subset["projectID"].nunique(),
        "active_parents": len(parents),
        "active_children": len(children),
        "pilot_records": int(subset["pilot"].sum()),
        "mean_words": subset["word_count"].mean(),
        "multilabel_child_records": int(
            subset["child_labels"].apply(len).gt(1).sum()
        )
    })

population_df = pd.DataFrame(population_results)

log(population_df.round(4).to_string(index=False))

target = df.loc[
    POPULATIONS["product_quality_nonpilot"]
].copy()

assert len(target) == 1726

log("\nProvisional research population:")

log(f"Requirements: {len(target)}")
log(f"Projects    : {target['projectID'].nunique()}")

log(
    "Population selection is provisional and "
    "defines a conditional classification task "
    "on known product-quality requirements."
)

# ============================================================
# 4. TAXONOMY SUITABILITY
# ============================================================

log("\n4. TAXONOMY SUITABILITY")
log("-" * 80)

taxonomy = read_table(
    "07_corrected_taxonomy_edges.csv"
)

taxonomy["child_support"] = pd.to_numeric(
    taxonomy["child_support"]
)

taxonomy["hierarchy_violations"] = pd.to_numeric(
    taxonomy["hierarchy_violations"]
)

assert len(taxonomy) == 40

hierarchy_violations = int(
    taxonomy["hierarchy_violations"].sum()
)

documented_parents = set(taxonomy["parent"])
documented_children = set(taxonomy["child"])

observed_children = set().union(
    *target["child_labels"]
)

zero_support_children = sorted(
    documented_children - observed_children
)

label_support = []

for level, column, universe in [
    ("characteristic", "parent_labels", documented_parents),
    ("subCharacteristic", "child_labels", documented_children)
]:

    for label in sorted(universe):

        mask = target[column].apply(
            lambda values: label in values
        )

        subset = target.loc[mask]

        support = len(subset)
        projects = subset["projectID"].nunique()

        label_support.append({
            "level": level,
            "label": label,
            "support": support,
            "projects": projects,
            "zero_support": support == 0,
            "single_project": projects == 1,
            "support_below_30": support < 30,
            "support_ge_30_projects_ge_5": (
                support >= 30 and projects >= 5
            )
        })

label_df = pd.DataFrame(label_support)

log(f"Documented product parents: {len(documented_parents)}")
log(f"Documented children       : {len(documented_children)}")
log(f"Observed children         : {len(observed_children)}")
log(f"Hierarchy violations      : {hierarchy_violations}")
log(f"Zero-support children     : {zero_support_children}")

for level, group in label_df.groupby("level"):

    active = group.loc[group["support"].gt(0)]

    log(f"\nLevel: {level}")
    log(f"Active labels: {len(active)}")

    log(
        f"Labels below 30 examples: "
        f"{active['support_below_30'].sum()}"
    )

    log(
        f"Single-project labels: "
        f"{active['single_project'].sum()}"
    )

    log(
        "Labels with >=30 records and >=5 projects: "
        f"{active['support_ge_30_projects_ge_5'].sum()}"
    )

# ============================================================
# 5. QUALITY ANNOTATION SUITABILITY
# ============================================================

log("\n5. QUALITY ANNOTATION SUITABILITY")
log("-" * 80)

reliability = read_table(
    "07B_recomputed_reliability.csv"
)

revision = read_table(
    "08_annotation_revision_summary.csv"
)

codebook = read_table(
    "05_original_annotation_codebook.csv"
)

quality_results = []

DEFECT_PROFILES = {
    "isConforming": {
        "name": "non_conformance",
        "defect_value": "0",
        "role": "PRIMARY_CANDIDATE"
    },

    "isAtomic": {
        "name": "non_singularity",
        "defect_value": "0",
        "role": "CONDITIONAL_CANDIDATE"
    },

    "isAmbiguous": {
        "name": "ambiguity",
        "defect_value": "1",
        "role": "EXPLORATORY_CANDIDATE"
    }
}

for variable, config in DEFECT_PROFILES.items():

    # Preserve raw binary values.
    # Semantic interpretation must be confirmed
    # against the authors' annotation definitions.

    zero = int(target[variable].eq("0").sum())
    one = int(target[variable].eq("1").sum())

    original_result = reliability.loc[
        reliability["analysis"].eq("original_inter_rater")
        & reliability["variable"].eq(variable)
        & reliability["scope"].eq("product_quality_nonpilot")
    ]

    assert len(original_result) == 1

    revision_result = revision.loc[
        revision["variable"].eq(variable)
        & revision["scope"].eq("all_applicable")
    ]

    assert len(revision_result) == 1

    kappa = float(
        original_result.iloc[0]["cohen_kappa"]
    )

    revision_rate = float(
        revision_result.iloc[0]["consensus_revision_pct"]
    )

    positive = target[variable].eq(
        config["defect_value"]
    )

    record = {
        "variable": variable,
        "candidate_defect": config["name"],
        "raw_zero_count": zero,
        "raw_one_count": one,
        "provisional_defect_value": config["defect_value"],
        "provisional_defect_count": int(positive.sum()),
        "positive_projects": target.loc[
            positive, "projectID"
        ].nunique(),
        "negative_projects": target.loc[
            ~positive, "projectID"
        ].nunique(),
        "original_nonpilot_product_kappa": kappa,
        "full_applicable_consensus_revision_pct": revision_rate,
        "candidate_role": config["role"],
        "semantic_verification": "MANUAL_CONFIRMATION_REQUIRED"
    }

    quality_results.append(record)

quality_df = pd.DataFrame(quality_results)

log(quality_df.round(4).to_string(index=False))

# ------------------------------------------------------------
# Explicit binary polarity evidence
# ------------------------------------------------------------

log("\nQUALITY LABEL SEMANTIC EVIDENCE")

semantic_evidence = []

patterns = {
    "isConforming": r"conform",
    "isAtomic": r"atomic|singular",
    "isAmbiguous": r"ambigu|unambigu"
}

for variable, pattern in patterns.items():

    log(f"\nVariable: {variable}")

    for index, row in codebook.iterrows():

        evidence = " | ".join(
            str(value) for value in row.values
        )

        if not re.search(
            pattern,
            evidence,
            flags=re.IGNORECASE
        ):
            continue

        semantic_evidence.append({
            "variable": variable,
            "codebook_row": index + 1,
            "family": row["family"],
            "label_or_rule": row["label_or_rule"],
            "decision_rule": row["decision_rule"],
            "exclusion_or_example": row["exclusion_or_example"]
        })

        # Display quality annotation rules,
        # not unrelated product taxonomy entries.

        if re.search(
            pattern,
            row["family"] + " " + row["label_or_rule"],
            flags=re.IGNORECASE
        ):

            log(f"  Rule: {row['label_or_rule']}")
            log(f"  Definition: {row['decision_rule']}")
            log(f"  Example: {row['exclusion_or_example']}")

log(
    "\nBinary polarity remains provisional until "
    "the displayed evidence is manually confirmed."
)

# ============================================================
# 6. LEAKAGE CONTROL SUITABILITY
# ============================================================

log("\n6. LEAKAGE CONTROL SUITABILITY")
log("-" * 80)

leakage = read_table(
    "09_leakage_scenario_summary.csv"
)

duplicates = read_table(
    "09_duplicate_summary.csv"
)

partition = read_table(
    "12_partition_feasibility_summary.csv"
)

reference = read_table(
    "13_reference_group_compatibility.csv"
)

reference["reference_group_violations"] = pd.to_numeric(
    reference["reference_group_violations"]
)

normalized = duplicates.loc[
    duplicates["mode"].eq("normalized")
].iloc[0]

log(
    f"Normalized duplicate groups: "
    f"{normalized['duplicate_groups']}"
)

log(
    f"Conflicting normalized groups: "
    f"{normalized['conflicting_groups']}"
)

log(
    f"Cross-project normalized groups: "
    f"{normalized['cross_project_groups']}"
)

candidate_designs = partition.loc[
    partition["scenario"].eq("normalized_plus_near_085")
].copy()

log("\nStrictest tested candidate designs:")

log(
    candidate_designs[
        [
            "scenario",
            "outer_folds",
            "min_train_records",
            "min_calibration_records",
            "min_test_records",
            "min_calibration_components",
            "min_test_components",
            "normalized_duplicate_violations",
            "near_085_violations",
            "unseen_child_label_fold_events"
        ]
    ].to_string(index=False)
)

reference_summary = (
    reference.groupby(
        ["scenario", "outer_folds"]
    )["reference_group_violations"]
    .sum()
    .reset_index()
)

log("\nReference group compatibility:")

log(reference_summary.to_string(index=False))

candidate = candidate_designs.loc[
    candidate_designs["outer_folds"].eq("3")
]

assert len(candidate) == 1

candidate = candidate.iloc[0]

leakage_pass = (
    int(candidate["normalized_duplicate_violations"]) == 0
    and int(candidate["near_085_violations"]) == 0
)

reference_candidate = reference_summary.loc[
    reference_summary["scenario"].eq(
        "normalized_plus_near_085"
    )
    & reference_summary["outer_folds"].eq("3")
]

reference_pass = (
    len(reference_candidate) == 1
    and int(
        reference_candidate.iloc[0]["reference_group_violations"]
    ) == 0
)

log(
    "\nCandidate detected-leakage control: "
    + ("PASS" if leakage_pass else "REVIEW")
)

log(
    "Candidate reference-group compatibility: "
    + ("PASS" if reference_pass else "REVIEW")
)

# ============================================================
# 7. STATISTICAL EVALUATION SUITABILITY
# ============================================================

log("\n7. STATISTICAL EVALUATION SUITABILITY")
log("-" * 80)

effective = read_table(
    "13_effective_sample_size_summary.csv"
)

power = read_table(
    "13_paired_detectable_differences.csv"
)

calibration = read_table(
    "13_calibration_risk_feasibility.csv"
)

evaluation = read_table(
    "13_label_evaluation_summary.csv"
)

defect_evaluation = read_table(
    "13_defect_evaluation_support.csv"
)

SCENARIO = "normalized_plus_near_085"
FOLDS = "3"


def select_candidate(table):

    return table.loc[
        table["scenario"].eq(SCENARIO)
        & table["outer_folds"].eq(FOLDS)
    ].copy()


effective_candidate = select_candidate(effective)

effective_candidate["assumed_icc"] = pd.to_numeric(
    effective_candidate["assumed_icc"]
)

power_candidate = select_candidate(power)

for column in [
    "assumed_icc",
    "assumed_discordance",
    "approx_detectable_difference_pp"
]:

    power_candidate[column] = pd.to_numeric(
        power_candidate[column]
    )

calibration_candidate = select_candidate(calibration)

calibration_candidate["hypothetical_target_risk"] = (
    pd.to_numeric(
        calibration_candidate["hypothetical_target_risk"]
    )
)

evaluation_candidate = select_candidate(evaluation)
defect_candidate = select_candidate(defect_evaluation)

log("\nEffective sample size sensitivity:")

log(effective_candidate.to_string(index=False))

power_selected = power_candidate.loc[
    np.isclose(
        power_candidate["assumed_discordance"],
        0.20
    )
]

power_summary = (
    power_selected.groupby("assumed_icc")
    ["approx_detectable_difference_pp"]
    .agg(["min", "max"])
    .reset_index()
)

log("\nHypothetical paired detectable differences:")

log(power_summary.round(4).to_string(index=False))

risk_10 = calibration_candidate.loc[
    np.isclose(
        calibration_candidate["hypothetical_target_risk"],
        0.10
    )
]

risk_bound_pass = risk_10[
    "component_count_meets_illustrative_bound"
].str.lower().eq("true").all()

log("\nIllustrative 10% component risk support:")

log(
    risk_10[
        [
            "fold",
            "calibration_records",
            "calibration_components",
            "component_zero_event_upper_bound",
            "minimum_independent_zero_event_units",
            "component_count_meets_illustrative_bound"
        ]
    ].to_string(index=False)
)

log("\nClassification support:")

log(evaluation_candidate.to_string(index=False))

log("\nDefect evaluation support:")

log(defect_candidate.to_string(index=False))

defect_support_pass = (
    len(defect_candidate) == 3
    and defect_candidate[
        "all_folds_30_test_examples_per_class"
    ].str.lower().eq("true").all()
    and defect_candidate[
        "all_folds_5_test_projects_per_class"
    ].str.lower().eq("true").all()
)

log(
    "\nDescriptive defect support: "
    + ("PASS" if defect_support_pass else "REVIEW")
)

log(
    "Illustrative 10% component risk bound: "
    + ("SUPPORTED" if risk_bound_pass else "NOT SUPPORTED")
)

log("Formal statistical power: NOT ESTABLISHED")

# ============================================================
# 8. RESEARCH QUESTION FEASIBILITY
# ============================================================

log("\n8. RESEARCH QUESTION FEASIBILITY")
log("-" * 80)

RQ_ASSESSMENTS = [
    {
        "research_question": "RQ1",
        "question": RESEARCH_QUESTIONS["RQ1"],
        "status": "CONDITIONALLY_FEASIBLE",
        "research_role": "PRIMARY",
        "supporting_evidence": (
            "Specification quality labels, hierarchical "
            "classification labels and project identifiers"
        ),
        "required_controls": (
            "Text length; label rarity; project clustering; "
            "label multiplicity; annotation-version sensitivity"
        ),
        "remaining_requirement": (
            "Obtain leakage-controlled classification errors "
            "and estimate defect-error associations"
        )
    },

    {
        "research_question": "RQ2",
        "question": RESEARCH_QUESTIONS["RQ2"],
        "status": "CONDITIONALLY_FEASIBLE",
        "research_role": "PRIMARY",
        "supporting_evidence": (
            "Binary quality labels have descriptive support "
            "in every candidate partition"
        ),
        "required_controls": (
            "Uncertainty; linguistic features; predicted "
            "multiplicity; training-only label frequencies"
        ),
        "remaining_requirement": (
            "Generate out-of-fold defect and classifier "
            "predictions; test incremental predictive value"
        )
    },

    {
        "research_question": "RQ3",
        "question": RESEARCH_QUESTIONS["RQ3"],
        "status": "FEASIBLE_WITH_RESTRICTED_CLAIMS",
        "research_role": "PRIMARY_CONDITIONAL",
        "supporting_evidence": (
            "Verified product taxonomy and leakage-controlled "
            "candidate partitions"
        ),
        "required_controls": (
            "Matched review budgets; matched coverage; "
            "hierarchical specificity; omission-aware loss"
        ),
        "remaining_requirement": (
            "Demonstrate empirical risk-coverage improvements; "
            "do not claim unsupported formal risk guarantees"
        )
    },

    {
        "research_question": "RQ4",
        "question": RESEARCH_QUESTIONS["RQ4"],
        "status": "EXPLORATORY",
        "research_role": "SECONDARY",
        "supporting_evidence": (
            "Multiple related annotation families exist"
        ),
        "required_controls": (
            "Independent-learning baselines; matched capacity; "
            "annotation dependency and revision sensitivity"
        ),
        "remaining_requirement": (
            "Proceed only after independent-learning "
            "feasibility is established"
        )
    }
]

rq_df = pd.DataFrame(RQ_ASSESSMENTS)

for record in RQ_ASSESSMENTS:

    log(f"\n{record['research_question']}")
    log(record["question"])
    log(f"Status: {record['status']}")
    log(f"Required next evidence: {record['remaining_requirement']}")

# ============================================================
# 9. RESEARCH RISK REGISTER
# ============================================================

log("\n9. RESEARCH RISK REGISTER")
log("-" * 80)

RISKS = [
    (
        "RISK01",
        "Mixed source encoding",
        "MEDIUM",
        "PARTIALLY_RESOLVED",
        "Preserve source files and review uncertain characters."
    ),
    (
        "RISK02",
        "Codebook dataset checksum mismatch",
        "HIGH",
        "UNRESOLVED",
        "Verify source-version identity or report the mismatch."
    ),
    (
        "RISK03",
        "Binary quality-label semantic polarity",
        "HIGH",
        "MANUAL_CONFIRMATION_REQUIRED",
        "Verify codebook definitions before target construction."
    ),
    (
        "RISK04",
        "Fine-grained label imbalance",
        "HIGH",
        "IDENTIFIED",
        "Report support-stratified results and uncertainty."
    ),
    (
        "RISK05",
        "Zero-support and single-project labels",
        "HIGH",
        "IDENTIFIED",
        "Preserve taxonomy and report unsupported label cases."
    ),
    (
        "RISK06",
        "Singularity annotation revisions",
        "HIGH",
        "UNRESOLVED",
        "Use annotation-version sensitivity and cautious claims."
    ),
    (
        "RISK07",
        "Weak original ambiguity agreement",
        "HIGH",
        "IDENTIFIED",
        "Treat ambiguity as exploratory and assess robustness."
    ),
    (
        "RISK08",
        "Ambiguity reference-version disagreement",
        "HIGH",
        "UNRESOLVED",
        "Do not equate alternative expert-reference metrics "
        "with current Zenodo reliability."
    ),
    (
        "RISK09",
        "Duplicate text with conflicting annotations",
        "HIGH",
        "IDENTIFIED",
        "Use connected project groups and conflict sensitivity."
    ),
    (
        "RISK10",
        "Near-duplicate leakage",
        "HIGH",
        "PARTIALLY_CONTROLLED",
        "Validate provisional lexical matches and group mappings."
    ),
    (
        "RISK11",
        "Annotation circularity",
        "HIGH",
        "NOT_PROVEN",
        "Exclude gold classification labels from operational inputs."
    ),
    (
        "RISK12",
        "Linguistic shortcuts",
        "HIGH",
        "IDENTIFIED",
        "Include simple text-feature control baselines."
    ),
    (
        "RISK13",
        "Project dependence",
        "HIGH",
        "IDENTIFIED",
        "Use grouped evaluation and cluster-aware uncertainty."
    ),
    (
        "RISK14",
        "Limited calibration components",
        "HIGH",
        "IDENTIFIED",
        "Use empirical calibration claims unless stronger "
        "guarantees are established."
    ),
    (
        "RISK15",
        "Unknown organizational and domain provenance",
        "MEDIUM",
        "UNRESOLVED",
        "Restrict claims to unseen project identifiers."
    ),
    (
        "RISK16",
        "External dataset generalization",
        "HIGH",
        "NOT_TESTED",
        "Audit external corpus compatibility and text overlap."
    ),
    (
        "RISK17",
        "Pilot annotation sensitivity",
        "MEDIUM",
        "IDENTIFIED",
        "Use non-pilot primary population and pilot sensitivity."
    ),
    (
        "RISK18",
        "Quality-bearing population selection",
        "HIGH",
        "IDENTIFIED",
        "Distinguish conditional product classification "
        "from end-to-end classification."
    ),
    (
        "RISK19",
        "Small detectable performance improvements",
        "HIGH",
        "IDENTIFIED",
        "Report effect sizes, grouped intervals and null results."
    ),
    (
        "RISK20",
        "Post-hoc protocol selection",
        "HIGH",
        "PREVENTIVE_CONTROL",
        "Freeze the experimental protocol before model testing."
    )
]

risk_df = pd.DataFrame(
    RISKS,
    columns=[
        "risk_id",
        "risk",
        "severity",
        "status",
        "mitigation"
    ]
)

log(
    risk_df[
        ["risk_id", "risk", "severity", "status"]
    ].to_string(index=False)
)

log(f"\nRegistered methodological risks: {len(risk_df)}")

# ============================================================
# 10. PROVISIONAL EXPERIMENTAL RECOMMENDATIONS
# ============================================================

log("\n10. PROVISIONAL EXPERIMENTAL RECOMMENDATIONS")
log("-" * 80)

recommendations = [
    (
        "P01",
        "Dataset",
        "PROMISE++",
        "CONDITIONAL"
    ),
    (
        "P02",
        "Primary population",
        "Non-pilot product-quality requirements",
        "PROVISIONAL"
    ),
    (
        "P03",
        "Outer evaluation",
        "Three-fold grouped evaluation",
        "PROVISIONAL"
    ),
    (
        "P04",
        "Leakage grouping",
        "Normalized duplicates plus lexical similarity >=0.85",
        "PROVISIONAL"
    ),
    (
        "P05",
        "Primary defect candidate",
        "Non-conformance",
        "PROVISIONAL"
    ),
    (
        "P06",
        "Secondary defect candidate",
        "Non-singularity with revision sensitivity",
        "CONDITIONAL"
    ),
    (
        "P07",
        "Exploratory defect",
        "Ambiguity",
        "EXPLORATORY"
    ),
    (
        "P08",
        "Classification",
        "Product characteristic and supported sub-characteristics",
        "PROVISIONAL"
    ),
    (
        "P09",
        "Rare labels",
        "Retain taxonomy; report support limitations",
        "RECOMMENDED"
    ),
    (
        "P10",
        "Selective prediction",
        "Empirical risk-coverage-specificity evaluation",
        "PROVISIONAL"
    ),
    (
        "P11",
        "Gold defects",
        "Oracle and diagnostic analysis only",
        "REQUIRED_CONTROL"
    ),
    (
        "P12",
        "Model development",
        "Independent classification and defect baselines first",
        "PROVISIONAL"
    ),
    (
        "P13",
        "Statistical evaluation",
        "Paired cluster-aware comparisons with uncertainty",
        "REQUIRED_CONTROL"
    ),
    (
        "P14",
        "Joint learning",
        "Optional after independent-learning feasibility",
        "EXPLORATORY"
    )
]

recommendation_df = pd.DataFrame(
    recommendations,
    columns=[
        "recommendation_id",
        "component",
        "recommendation",
        "status"
    ]
)

log(recommendation_df.to_string(index=False))

# ============================================================
# 11. DATASET SUITABILITY GATES
# ============================================================

log("\n11. DATASET SUITABILITY GATES")
log("-" * 80)

gates = [
    {
        "gate": "G01A",
        "criterion": "Dataset structural integrity",
        "status": "PASS",
        "blocking_for_modeling": True
    },
    {
        "gate": "G01B",
        "criterion": "Documented taxonomy consistency",
        "status": (
            "PASS" if hierarchy_violations == 0 else "FAIL"
        ),
        "blocking_for_modeling": True
    },
    {
        "gate": "G01C",
        "criterion": "Detected leakage control",
        "status": (
            "CONDITIONAL_PASS"
            if leakage_pass and reference_pass
            else "FAIL"
        ),
        "blocking_for_modeling": True
    },
    {
        "gate": "G01D",
        "criterion": "Descriptive defect sample support",
        "status": (
            "PASS" if defect_support_pass else "REVIEW"
        ),
        "blocking_for_modeling": False
    },
    {
        "gate": "G01E",
        "criterion": "Quality annotation semantic verification",
        "status": "PENDING",
        "blocking_for_modeling": True
    },
    {
        "gate": "G01F",
        "criterion": "Annotation-version suitability",
        "status": "CONDITIONAL",
        "blocking_for_modeling": True
    },
    {
        "gate": "G01G",
        "criterion": "Full fine-grained label support",
        "status": "LIMITED",
        "blocking_for_modeling": False
    },
    {
        "gate": "G01H",
        "criterion": "Formal risk-control guarantee",
        "status": "NOT_ESTABLISHED",
        "blocking_for_modeling": False
    },
    {
        "gate": "G01I",
        "criterion": "External generalization",
        "status": "NOT_TESTED",
        "blocking_for_modeling": False
    },
    {
        "gate": "G01J",
        "criterion": "Final experimental protocol",
        "status": "PENDING",
        "blocking_for_modeling": True
    }
]

gate_df = pd.DataFrame(gates)

log(gate_df.to_string(index=False))

hard_failure = any(
    gate["blocking_for_modeling"]
    and gate["status"] == "FAIL"
    for gate in gates
)

if hard_failure:

    final_status = "NOT_CURRENTLY_SUITABLE"

else:

    final_status = "CONDITIONALLY_SUITABLE"

# ============================================================
# 12. GENERATE SUMMARY FIGURES
# ============================================================

log("\n12. GENERATE SUMMARY FIGURES")
log("-" * 80)

fig, ax = plt.subplots(figsize=(10, 6))

plot = population_df.sort_values(
    "records",
    ascending=True
)

bars = ax.barh(
    plot["population"],
    plot["records"]
)

ax.bar_label(bars, padding=4)

ax.set_xlim(
    0,
    plot["records"].max() * 1.15
)

ax.set_xlabel("Records")
ax.set_title("14 | Final research population profile")

save_figure(
    fig,
    "14_final_population_profile.png"
)

fig, ax = plt.subplots(figsize=(9, 6))

names = quality_df["candidate_defect"]

bars = ax.bar(
    names,
    quality_df["original_nonpilot_product_kappa"]
)

ax.bar_label(
    bars,
    fmt="%.3f",
    padding=4
)

ax.set_ylim(0, 1.10)
ax.set_ylabel("Original inter-rater Cohen's kappa")

ax.set_title(
    "14 | Original quality annotation reliability"
)

save_figure(
    fig,
    "14_quality_annotation_reliability.png"
)

fig, ax = plt.subplots(figsize=(9, 6))

risk_counts = (
    risk_df["severity"]
    .value_counts()
)

bars = ax.bar(
    risk_counts.index,
    risk_counts.values
)

ax.bar_label(bars, padding=4)

ax.set_ylim(
    0,
    risk_counts.max() * 1.20
)

ax.set_ylabel("Registered risks")

ax.set_title(
    "14 | Methodological risk severity profile"
)

save_figure(
    fig,
    "14_methodological_risk_profile.png"
)

# ============================================================
# 13. SAVE FINAL ASSESSMENT TABLES
# ============================================================

tables = {
    "14_audit_completion_inventory.csv":
        audit_df,

    "14_final_population_profile.csv":
        population_df,

    "14_final_taxonomy_support.csv":
        label_df,

    "14_quality_annotation_suitability.csv":
        quality_df,

    "14_quality_label_semantic_evidence.csv":
        semantic_evidence,

    "14_candidate_partition_designs.csv":
        candidate_designs,

    "14_research_question_feasibility.csv":
        rq_df,

    "14_methodological_risk_register.csv":
        risk_df,

    "14_experimental_recommendations.csv":
        recommendation_df,

    "14_dataset_suitability_gates.csv":
        gate_df
}

for filename, data in tables.items():

    save_table(filename, data)

# ============================================================
# 14. SAVE MACHINE-READABLE SUITABILITY MANIFEST
# ============================================================

assessment = {
    "assessment_date": datetime.now().isoformat(),
    "phase": 2,
    "dataset": DATASET.name,
    "dataset_sha256": actual_hash,
    "dataset_records": int(len(df)),
    "dataset_projects": int(df["projectID"].nunique()),
    "quality_assessed_records": int(
        df["quality_assessed"].sum()
    ),
    "candidate_population": {
        "name": "product_quality_nonpilot",
        "records": int(len(target)),
        "projects": int(target["projectID"].nunique())
    },
    "taxonomy": {
        "documented_parents": len(documented_parents),
        "documented_children": len(documented_children),
        "observed_children": len(observed_children),
        "zero_support_children": zero_support_children,
        "hierarchy_violations": hierarchy_violations
    },
    "audit_completion": {
        "previous_reports_available": audit_available,
        "previous_reports_expected": len(EXPECTED_REPORTS)
    },
    "provisional_partition": {
        "scenario": SCENARIO,
        "outer_folds": int(FOLDS),
        "detected_leakage_check": bool(leakage_pass),
        "reference_group_check": bool(reference_pass),
        "finalized": False
    },
    "suitability": final_status,
    "research_questions": RQ_ASSESSMENTS,
    "formal_power_established": False,
    "formal_risk_guarantee_established": False,
    "binary_semantic_verification_complete": False,
    "annotation_version_approval": False,
    "experimental_protocol_finalized": False,
    "modeling_approved": False,
    "model_training_performed": False,
    "records_removed": 0,
    "labels_modified": 0,
    "next_phase": "Dataset preparation and experimental protocol"
}

assessment_path = (
    VALIDATED_DIR /
    "14_final_dataset_suitability_manifest.json"
)

assessment_path.write_text(
    json.dumps(
        assessment,
        ensure_ascii=False,
        indent=2
    ),
    encoding="utf-8"
)

SAVED.append(assessment_path)

# ============================================================
# 15. FINAL RESEARCH DECISION
# ============================================================

log("\n" + "=" * 80)
log("14 | FINAL DATASET SUITABILITY DECISION")
log("=" * 80)

log(f"Dataset                      : PROMISE++")
log(f"Total records                : {len(df)}")
log(f"Total projects               : {df['projectID'].nunique()}")
log(f"Quality-assessed records     : {df['quality_assessed'].sum()}")
log(f"Candidate research records   : {len(target)}")
log(f"Candidate research projects  : {target['projectID'].nunique()}")
log(f"Product-quality parents      : {len(documented_parents)}")
log(f"Observed sub-characteristics : {len(observed_children)}")
log(f"Hierarchy violations         : {hierarchy_violations}")
log(f"Registered research risks    : {len(risk_df)}")

log("\nRESEARCH QUESTION STATUS")

log(
    rq_df[
        [
            "research_question",
            "status",
            "research_role"
        ]
    ].to_string(index=False)
)

log("\nFINAL GATE STATUS")

log(gate_df.to_string(index=False))

log("\nFINAL ASSESSMENT")

log(f"Dataset suitability : {final_status}")

log(
    "Phase 2 audit reports: "
    f"{audit_available + 1}/18 including this report"
)

log("Provisional primary evaluation : Three-fold grouped")
log("Provisional leakage threshold  : 0.85")
log("Primary defect candidate       : Non-conformance")
log("Defect-error relationship      : NOT TESTED")
log("Method effectiveness           : NOT ESTABLISHED")
log("Architecture finalized          : NO")
log("Experimental protocol finalized : NO")
log("Model training                  : NO")
log("Modeling approval               : PENDING")
log("Records removed                 : 0")
log("Dataset modified                : NO")

log("\nREQUIRED BEFORE MODEL TRAINING")

log("1. Confirm binary annotation semantics.")
log("2. Resolve or document source-version differences.")
log("3. Finalize target population and hierarchy policy.")
log("4. Freeze leakage-controlled evaluation partitions.")
log("5. Define baseline models and control features.")
log("6. Define evaluation metrics and hierarchical loss.")
log("7. Define grouped statistical inference.")
log("8. Separate training, tuning and risk calibration.")
log("9. Document experimental success and failure criteria.")
log("10. Obtain final protocol approval.")

log("\nNEXT PHASE")

log(
    "Phase 3 | Dataset Preparation "
    "and Experimental Protocol Design"
)

log(
    "\nThe suitability decision is conditional. "
    "Dataset exploration does not establish novelty, "
    "predictive effectiveness or statistical significance."
)

report_path = (
    REPORT_DIR /
    "14_final_dataset_suitability_report.txt"
)

log("\nSAVED OUTPUTS")
log("-" * 80)

for path in SAVED + [report_path]:

    log(str(path.relative_to(ROOT)))

log("\n" + "=" * 80)
log("14 | FINAL DATASET SUITABILITY ASSESSMENT COMPLETED")
log("=" * 80)

report_path.write_text(
    "\n".join(REPORT) + "\n",
    encoding="utf-8"
)
