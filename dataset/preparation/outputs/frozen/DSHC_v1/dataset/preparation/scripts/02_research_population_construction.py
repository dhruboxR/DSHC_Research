from pathlib import Path
from datetime import datetime
from collections import Counter

import hashlib
import json

import pandas as pd
import numpy as np

# ============================================================
# DSHC RESEARCH
# PHASE 3 | DATASET PREPARATION
# 02 | RESEARCH POPULATION CONSTRUCTION
# ============================================================

ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"

EXP = ROOT / "dataset/exploration/outputs"
PREP = ROOT / "dataset/preparation/outputs"

REPORT_DIR = PREP / "reports"
TABLE_DIR = PREP / "tables"
VALIDATED_DIR = PREP / "validated"

DATASET = EXP / "validated/Promise++_utf8_candidate.csv"

INITIALIZATION = (
    VALIDATED_DIR / "00_phase3_initialization_manifest.json"
)

ANNOTATION_MANIFEST = (
    VALIDATED_DIR /
    "01_annotation_semantics_version_manifest.json"
)

PROVENANCE = (
    EXP / "tables/08_requirement_provenance_profile.csv"
)

DUPLICATES = (
    EXP / "tables/09_duplicate_records.csv"
)

DUPLICATE_GROUPS = (
    EXP / "tables/09_duplicate_groups.csv"
)

SENSITIVITY = (
    TABLE_DIR / "01_sensitivity_population_membership.csv"
)

REPORT = []
SAVED = []

QUALITY_COLUMNS = [
    "isConforming",
    "isAtomic",
    "isAmbiguous"
]


def log(message=""):
    print(message)
    REPORT.append(str(message))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):

    return pd.read_csv(
        path,
        encoding="utf-8",
        dtype=str,
        keep_default_na=False,
        na_filter=False
    )


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def split_labels(value):

    return frozenset(
        token.strip()
        for token in value.split(";")
        if token.strip()
    )


def save_csv(path, data):

    if not isinstance(data, pd.DataFrame):
        data = pd.DataFrame(data)

    data.to_csv(
        path,
        index=False,
        encoding="utf-8"
    )

    SAVED.append(path)


def parse_boolean(series):

    values = series.str.strip().str.lower()

    if not values.isin(["true", "false"]).all():

        raise ValueError(
            f"Unexpected Boolean values: {series.name}"
        )

    return values.eq("true")


def pct(n, total):

    return 100 * n / total if total else np.nan


log("=" * 80)
log("DSHC RESEARCH")
log("PHASE 3 | DATASET PREPARATION")
log("02 | RESEARCH POPULATION CONSTRUCTION")
log("=" * 80)

log(f"Execution time: {datetime.now().isoformat()}")

# ============================================================
# 1. SOURCE INTEGRITY VERIFICATION
# ============================================================

log("\n1. SOURCE INTEGRITY VERIFICATION")
log("-" * 80)

initialization = read_json(INITIALIZATION)
annotation = read_json(ANNOTATION_MANIFEST)

assert initialization["workspace_validated"] is True
assert annotation["semantic_evidence_collected"] is True

dataset_hash = sha256(DATASET)

assert dataset_hash == initialization[
    "source_dataset_sha256"
]

assert dataset_hash == annotation["dataset_sha256"]

for artifact in initialization["source_inventory"]:

    path = ROOT / artifact["path"]

    if sha256(path) != artifact["sha256"]:

        raise ValueError(
            f"Inherited source artifact changed: {path}"
        )

df = read_csv(DATASET)

assert len(df) == 3650
assert df["requirementID"].is_unique
assert df["projectID"].nunique() == 88
assert df["requirementText"].str.strip().ne("").all()

RAW_COLUMNS = list(df.columns)

log(f"Records : {len(df)}")
log(f"Projects: {df['projectID'].nunique()}")
log("Inherited artifact integrity: PASS")
log("Dataset checksum: PASS")

# ============================================================
# 2. DEFINE POPULATION ELIGIBILITY
# ============================================================

log("\n2. POPULATION ELIGIBILITY")
log("-" * 80)

df["is_pilot"] = df["pilotFlag"].eq("1")

df["is_non_requirement"] = (
    df["requirementType"].eq("NRQ")
)

df["quality_assessed"] = df[
    QUALITY_COLUMNS
].isin(["0", "1"]).all(axis=1)

df["quality_bearing"] = (
    df["hasQualityProperty"].eq("1")
)

df["parent_labels"] = (
    df["characteristic"].apply(split_labels)
)

df["child_labels"] = (
    df["subCharacteristic"].apply(split_labels)
)

df["has_parent_label"] = (
    df["parent_labels"].apply(bool)
)

df["has_child_label"] = (
    df["child_labels"].apply(bool)
)

df["quality_in_use"] = df[
    "parent_labels"
].apply(
    lambda labels: "Quality-in-use" in labels
)

df["word_count"] = (
    df["requirementText"].str.split().str.len()
)

df["character_count"] = (
    df["requirementText"].str.len()
)

df["parent_cardinality"] = (
    df["parent_labels"].apply(len)
)

df["child_cardinality"] = (
    df["child_labels"].apply(len)
)

# Verify previously established structural relationships.

assert not (
    df["is_non_requirement"]
    & df["quality_assessed"]
).any()

assert not (
    df["has_child_label"]
    & ~df["quality_bearing"]
).any()

assert not (
    df["has_child_label"]
    & ~df["has_parent_label"]
).any()

assert df["is_non_requirement"].sum() == 171
assert df["quality_assessed"].sum() == 3479
assert df["is_pilot"].sum() == 199
assert df["quality_bearing"].sum() == 1868
assert df["has_child_label"].sum() == 1861
assert df["quality_in_use"].sum() == 7

all_records = pd.Series(
    True, index=df.index
)

# ============================================================
# 3. CONSTRUCT RESEARCH POPULATIONS
# ============================================================

log("\n3. RESEARCH POPULATION CONSTRUCTION")
log("-" * 80)

POPULATIONS = {
    "all_entries":
        all_records,

    "all_software_requirements":
        ~df["is_non_requirement"],

    "quality_assessed":
        df["quality_assessed"],

    "quality_assessed_nonpilot": (
        df["quality_assessed"]
        & ~df["is_pilot"]
    ),

    "quality_bearing": (
        df["quality_assessed"]
        & df["quality_bearing"]
    ),

    "quality_bearing_nonpilot": (
        df["quality_assessed"]
        & df["quality_bearing"]
        & ~df["is_pilot"]
    ),

    "product_quality": (
        df["quality_assessed"]
        & df["has_child_label"]
    ),

    "product_quality_nonpilot": (
        df["quality_assessed"]
        & df["has_child_label"]
        & ~df["is_pilot"]
    ),

    "product_quality_pilot": (
        df["quality_assessed"]
        & df["has_child_label"]
        & df["is_pilot"]
    ),

    "quality_in_use_only": (
        df["quality_in_use"]
        & ~df["has_child_label"]
    ),

    "non_requirement_entries":
        df["is_non_requirement"]
}

PRIMARY = "product_quality_nonpilot"

primary_mask = POPULATIONS[PRIMARY]

candidate = df.loc[primary_mask].copy()

assert len(candidate) == 1726
assert candidate["projectID"].nunique() == 82

assert len(
    df.loc[POPULATIONS["quality_assessed_nonpilot"]]
) == 3281

assert len(
    df.loc[POPULATIONS["product_quality"]]
) == 1861

assert len(
    df.loc[POPULATIONS["product_quality_pilot"]]
) == 135

# ============================================================
# 4. PROVISIONAL POPULATION ROLES
# ============================================================

POPULATION_ROLES = {
    "all_entries":
        "SOURCE_REFERENCE",

    "all_software_requirements":
        "SOURCE_REFERENCE",

    "quality_assessed":
        "DEFECT_ANALYSIS_REFERENCE",

    "quality_assessed_nonpilot":
        "ALTERNATIVE_DEFECT_TRAINING_POPULATION",

    "quality_bearing":
        "ALTERNATIVE_CLASSIFICATION_POPULATION",

    "quality_bearing_nonpilot":
        "ALTERNATIVE_CLASSIFICATION_POPULATION",

    "product_quality":
        "PILOT_INCLUSIVE_SENSITIVITY",

    "product_quality_nonpilot":
        "PROPOSED_PRIMARY_POPULATION",

    "product_quality_pilot":
        "PILOT_SENSITIVITY_ONLY",

    "quality_in_use_only":
        "OUTSIDE_PRIMARY_PRODUCT_TAXONOMY",

    "non_requirement_entries":
        "OUTSIDE_PRIMARY_TASK"
}

population_summary = []
population_membership = df[
    ["requirementID", "projectID"]
].copy()

for name, mask in POPULATIONS.items():

    subset = df.loc[mask]

    population_membership[name] = mask

    parents = set().union(
        *subset["parent_labels"]
    )

    children = set().union(
        *subset["child_labels"]
    )

    record = {
        "population": name,
        "role": POPULATION_ROLES[name],
        "records": len(subset),
        "projects": subset["projectID"].nunique(),
        "source_dataset_pct": pct(
            len(subset), len(df)
        ),
        "pilot_records": int(
            subset["is_pilot"].sum()
        ),
        "active_parent_labels": len(parents),
        "active_child_labels": len(children),
        "multilabel_parent_records": int(
            subset["parent_cardinality"].gt(1).sum()
        ),
        "multilabel_child_records": int(
            subset["child_cardinality"].gt(1).sum()
        ),
        "mean_words": (
            float(subset["word_count"].mean())
            if len(subset) else np.nan
        )
    }

    population_summary.append(record)

    log(
        f"{name:38s} | "
        f"N={len(subset):4d} | "
        f"Projects={record['projects']:2d}"
    )

population_df = pd.DataFrame(population_summary)

# ============================================================
# 5. EXCLUSION ACCOUNTING
# ============================================================

log("\n4. PRIMARY POPULATION EXCLUSION ACCOUNTING")
log("-" * 80)

# Mutually exclusive accounting categories.
# Exclusion here means outside the candidate task,
# not deletion from the source dataset.

df["primary_population_status"] = np.select(
    [
        df["is_non_requirement"],

        ~df["quality_assessed"],

        df["is_pilot"],

        df["quality_in_use"]
        & ~df["has_child_label"],

        ~df["quality_bearing"],

        ~df["has_child_label"]
    ],
    [
        "NON_REQUIREMENT",
        "QUALITY_NOT_ASSESSED",
        "PILOT_RECORD",
        "QUALITY_IN_USE_ONLY",
        "NO_PRODUCT_QUALITY_PROPERTY",
        "NO_CHILD_ANNOTATION"
    ],
    default="INCLUDED"
)

included = df[
    "primary_population_status"
].eq("INCLUDED")

assert included.equals(primary_mask)

exclusion_results = []

for reason, subset in df.groupby(
    "primary_population_status"
):

    exclusion_results.append({
        "status": reason,
        "records": len(subset),
        "projects": subset["projectID"].nunique(),
        "source_dataset_pct": pct(
            len(subset), len(df)
        )
    })

exclusion_df = pd.DataFrame(
    exclusion_results
)

assert exclusion_df["records"].sum() == len(df)

log(
    exclusion_df.round(4).to_string(index=False)
)

log(
    f"\nIncluded in primary candidate: "
    f"{primary_mask.sum()}"
)

log(
    f"Outside primary candidate: "
    f"{(~primary_mask).sum()}"
)

log("Records deleted from source dataset: 0")

population_membership[
    "primary_population_status"
] = df["primary_population_status"]

# ============================================================
# 6. ANNOTATION PROVENANCE INTEGRATION
# ============================================================

log("\n5. ANNOTATION PROVENANCE INTEGRATION")
log("-" * 80)

provenance = read_csv(PROVENANCE)

assert provenance["requirementID"].is_unique

assert set(provenance["requirementID"]) == set(
    df["requirementID"]
)

provenance = provenance.set_index(
    "requirementID"
)

aligned = provenance.loc[
    df["requirementID"]
].copy()

aligned.index = df.index

assert aligned["projectID"].eq(
    df["projectID"]
).all()

df["historical_text_changed"] = parse_boolean(
    aligned["text_changed"]
)

df["historical_text_unchanged"] = (
    ~df["historical_text_changed"]
)

PROVENANCE_FLAGS = [
    "original_disagreement",
    "consensus_revised",
    "agrees_both"
]

for variable in QUALITY_COLUMNS:

    for suffix in PROVENANCE_FLAGS:

        source_column = f"{variable}_{suffix}"

        output_column = (
            f"audit_{variable}_{suffix}"
        )

        df[output_column] = parse_boolean(
            aligned[source_column]
        )

log(
    "Matched provenance records: "
    f"{len(aligned)}"
)

log(
    "Historical text differences: "
    f"{df['historical_text_changed'].sum()}"
)

assert df[
    "historical_text_changed"
].sum() == 385

log(
    "Provenance fields are audit metadata, "
    "not operational prediction features."
)

# ============================================================
# 7. DUPLICATE AND ANNOTATION CONFLICT FLAGS
# ============================================================

log("\n6. DUPLICATE AND CONFLICT FLAGS")
log("-" * 80)

duplicates = read_csv(DUPLICATES)

duplicate_groups = read_csv(
    DUPLICATE_GROUPS
)

normalized_records = duplicates.loc[
    duplicates["mode"].eq("normalized")
].copy()

normalized_groups = duplicate_groups.loc[
    duplicate_groups["mode"].eq("normalized")
].copy()

assert normalized_records[
    "requirementID"
].is_unique

assert normalized_groups[
    "group_id"
].is_unique

duplicate_map = normalized_records.set_index(
    "requirementID"
)["group_id"]

df["normalized_duplicate_group"] = (
    df["requirementID"]
    .map(duplicate_map)
    .fillna("")
)

df["has_normalized_duplicate"] = (
    df["normalized_duplicate_group"].ne("")
)

conflict_flag = parse_boolean(
    normalized_groups[
        "has_substantive_conflict"
    ]
)

conflict_group_ids = set(
    normalized_groups.loc[
        conflict_flag, "group_id"
    ]
)

df["has_duplicate_annotation_conflict"] = (
    df["normalized_duplicate_group"]
    .isin(conflict_group_ids)
)

assert df[
    "has_normalized_duplicate"
].sum() == 174

assert len(conflict_group_ids) == 47

log(
    "Normalized duplicate groups: "
    f"{len(normalized_groups)}"
)

log(
    "Duplicate-affected source records: "
    f"{df['has_normalized_duplicate'].sum()}"
)

log(
    "Duplicate groups with substantive conflicts: "
    f"{len(conflict_group_ids)}"
)

log(
    "Primary candidate duplicate records: "
    f"{df.loc[primary_mask, 'has_normalized_duplicate'].sum()}"
)

log(
    "Primary candidate conflict-affected records: "
    f"{df.loc[primary_mask, 'has_duplicate_annotation_conflict'].sum()}"
)

log("Duplicate removal: NOT PERFORMED")
log("Conflict resolution: PENDING")

# ============================================================
# 8. ANNOTATION SENSITIVITY POPULATIONS
# ============================================================

log("\n7. ANNOTATION SENSITIVITY POPULATIONS")
log("-" * 80)

sensitivity = read_csv(SENSITIVITY)

assert sensitivity[
    "requirementID"
].is_unique

assert set(
    sensitivity["requirementID"]
) == set(
    df.loc[primary_mask, "requirementID"]
)

sensitivity = sensitivity.set_index(
    "requirementID"
)

candidate = df.loc[primary_mask].copy()

aligned_sensitivity = sensitivity.loc[
    candidate["requirementID"]
].copy()

aligned_sensitivity.index = candidate.index

assert aligned_sensitivity[
    "projectID"
].eq(candidate["projectID"]).all()

sensitivity_membership = candidate[
    ["requirementID", "projectID"]
].copy()

sensitivity_summary = []

EXPECTED_STABLE_SUBSETS = {
    "isConforming": 1468,
    "isAtomic": 1043,
    "isAmbiguous": 979
}

for variable in QUALITY_COLUMNS:

    log(f"\nVariable: {variable}")

    scopes = {
        "all_candidate":
            pd.Series(
                True, index=candidate.index
            ),

        "unchanged_text":
            candidate["historical_text_unchanged"],

        "consensus_preserved":
            candidate[
                f"audit_{variable}_agrees_both"
            ],

        "unchanged_consensus_preserved": (
            candidate["historical_text_unchanged"]
            & candidate[
                f"audit_{variable}_agrees_both"
            ]
        ),

        "consensus_revised":
            candidate[
                f"audit_{variable}_consensus_revised"
            ]
    }

    for scope, mask in scopes.items():

        column = f"{variable}_{scope}"

        prior_mask = parse_boolean(
            aligned_sensitivity[column]
        )

        assert mask.equals(prior_mask)

        sensitivity_membership[column] = mask

        subset = candidate.loc[mask]

        record = {
            "variable": variable,
            "scope": scope,
            "records": len(subset),
            "projects": subset["projectID"].nunique(),
            "raw_zero_count": int(
                subset[variable].eq("0").sum()
            ),
            "raw_one_count": int(
                subset[variable].eq("1").sum()
            ),
            "candidate_pct": pct(
                len(subset), len(candidate)
            )
        }

        sensitivity_summary.append(record)

        log(
            f"  {scope:34s} | "
            f"N={len(subset):4d} | "
            f"Projects={record['projects']:2d}"
        )

        if scope == "unchanged_consensus_preserved":

            assert len(subset) == (
                EXPECTED_STABLE_SUBSETS[variable]
            )

log("\nSensitivity membership reconciliation: PASS")

log(
    "Consensus-preserved subsets are sensitivity "
    "populations, not independently verified ground truth."
)

# ============================================================
# 9. ADDITIONAL CANDIDATE SENSITIVITY FLAGS
# ============================================================

log("\n8. ADDITIONAL SENSITIVITY FLAGS")
log("-" * 80)

additional_scopes = {
    "no_detected_normalized_duplicate": (
        ~candidate["has_normalized_duplicate"]
    ),

    "no_detected_duplicate_annotation_conflict": (
        ~candidate["has_duplicate_annotation_conflict"]
    ),

    "single_child_label": (
        candidate["child_cardinality"].eq(1)
    ),

    "multiple_child_labels": (
        candidate["child_cardinality"].gt(1)
    ),

    "all_three_original_consensus_preserved": (
        candidate[
            [
                f"audit_{variable}_agrees_both"
                for variable in QUALITY_COLUMNS
            ]
        ].all(axis=1)
    )
}

additional_summary = []

for name, mask in additional_scopes.items():

    sensitivity_membership[name] = mask

    subset = candidate.loc[mask]

    additional_summary.append({
        "scope": name,
        "records": len(subset),
        "projects": subset["projectID"].nunique(),
        "candidate_pct": pct(
            len(subset), len(candidate)
        )
    })

    log(
        f"{name:45s} | "
        f"N={len(subset):4d} | "
        f"Projects={subset['projectID'].nunique():2d}"
    )

# ============================================================
# 10. LABEL SUPPORT RECONCILIATION
# ============================================================

log("\n9. LABEL SUPPORT RECONCILIATION")
log("-" * 80)

label_support = []

for population_name in [
    "quality_assessed_nonpilot",
    "product_quality",
    "product_quality_nonpilot"
]:

    subset = df.loc[
        POPULATIONS[population_name]
    ]

    for level, column in [
        ("characteristic", "parent_labels"),
        ("subCharacteristic", "child_labels")
    ]:

        counts = Counter()

        for labels in subset[column]:

            counts.update(labels)

        for label, support in sorted(
            counts.items()
        ):

            mask = subset[column].apply(
                lambda labels: label in labels
            )

            projects = subset.loc[
                mask, "projectID"
            ].nunique()

            label_support.append({
                "population": population_name,
                "level": level,
                "label": label,
                "support": support,
                "projects": projects,
                "single_project": projects == 1,
                "support_below_30": support < 30
            })

label_df = pd.DataFrame(label_support)

primary_labels = label_df.loc[
    label_df["population"].eq(PRIMARY)
]

parents = primary_labels.loc[
    primary_labels["level"].eq("characteristic")
]

children = primary_labels.loc[
    primary_labels["level"].eq("subCharacteristic")
]

assert len(parents) == 9
assert len(children) == 39

assert children[
    "support_below_30"
].sum() == 25

assert children[
    "single_project"
].sum() == 2

log(f"Active parent labels: {len(parents)}")
log(f"Active child labels : {len(children)}")

log(
    "Child labels below 30 records: "
    f"{children['support_below_30'].sum()}"
)

log(
    "Single-project child labels: "
    f"{children['single_project'].sum()}"
)

log("Rare labels removed: 0")

# ============================================================
# 11. FIELD AVAILABILITY POLICY
# ============================================================

log("\n10. FIELD AVAILABILITY POLICY")
log("-" * 80)

field_policy = [
    {
        "field": "requirementText",
        "role": "RAW_MODEL_INPUT",
        "operational_input": True,
        "restriction": (
            "Preserve released text; fit learned "
            "preprocessing using training data only."
        )
    },
    {
        "field": "requirementID",
        "role": "IDENTIFIER",
        "operational_input": False,
        "restriction": "Record alignment only."
    },
    {
        "field": "projectID",
        "role": "GROUPING_METADATA",
        "operational_input": False,
        "restriction": (
            "Partition construction and grouped evaluation."
        )
    },
    {
        "field": "characteristic",
        "role": "GOLD_CLASSIFICATION_TARGET",
        "operational_input": False,
        "restriction": (
            "Gold parent labels must not be supplied "
            "to operational child classifiers."
        )
    },
    {
        "field": "subCharacteristic",
        "role": "GOLD_CLASSIFICATION_TARGET",
        "operational_input": False,
        "restriction": "Supervision and evaluation only."
    },
    {
        "field": "hasQualityProperty",
        "role": "POPULATION_ELIGIBILITY",
        "operational_input": False,
        "restriction": (
            "Conditional task definition, not an "
            "inference-time feature."
        )
    }
]

for variable in QUALITY_COLUMNS:

    field_policy.append({
        "field": variable,
        "role": "RAW_DEFECT_ANNOTATION",
        "operational_input": False,
        "restriction": (
            "Preserve raw values until semantic approval; "
            "gold annotations are not operational inputs."
        )
    })

for column in [
    "_OriginalClass_",
    "requirementType",
    "constraintCategory",
    "pilotFlag"
]:

    field_policy.append({
        "field": column,
        "role": "GOLD_OR_SOURCE_METADATA",
        "operational_input": False,
        "restriction": (
            "Diagnostic or sensitivity analysis only."
        )
    })

for column in [
    "word_count",
    "character_count"
]:

    field_policy.append({
        "field": column,
        "role": "TEXT_DERIVED_CONTROL",
        "operational_input": True,
        "restriction": (
            "Recompute from input text at inference."
        )
    })

for column in [
    "parent_cardinality",
    "child_cardinality",
    "historical_text_changed",
    "historical_text_unchanged",
    "normalized_duplicate_group",
    "has_normalized_duplicate",
    "has_duplicate_annotation_conflict"
]:

    field_policy.append({
        "field": column,
        "role": "AUDIT_METADATA",
        "operational_input": False,
        "restriction": (
            "Exclude from operational predictor inputs."
        )
    })

for variable in QUALITY_COLUMNS:

    for suffix in PROVENANCE_FLAGS:

        field_policy.append({
            "field": f"audit_{variable}_{suffix}",
            "role": "HISTORICAL_ANNOTATION_AUDIT",
            "operational_input": False,
            "restriction": "Sensitivity analysis only."
        })

policy_df = pd.DataFrame(field_policy)

log(
    policy_df.groupby("role")
    .size()
    .to_string()
)

# ============================================================
# 12. EXPORT CANDIDATE RESEARCH DATA
# ============================================================

log("\n11. EXPORT CANDIDATE RESEARCH DATA")
log("-" * 80)

# Raw annotation values are preserved.
# No final binary target transformation is performed.

primary_path = (
    VALIDATED_DIR /
    "02_primary_population_candidate.csv"
)

defect_population_path = (
    VALIDATED_DIR /
    "02_defect_population_candidate.csv"
)

pilot_inclusive_path = (
    VALIDATED_DIR /
    "02_pilot_inclusive_population_candidate.csv"
)

save_csv(
    primary_path,
    df.loc[primary_mask, RAW_COLUMNS]
)

save_csv(
    defect_population_path,
    df.loc[
        POPULATIONS["quality_assessed_nonpilot"],
        RAW_COLUMNS
    ]
)

save_csv(
    pilot_inclusive_path,
    df.loc[
        POPULATIONS["product_quality"],
        RAW_COLUMNS
    ]
)

# Separate text inputs and annotations to reduce
# accidental inclusion of gold labels as features.

candidate = df.loc[primary_mask].copy()

text_path = (
    VALIDATED_DIR /
    "02_primary_candidate_text_inputs.csv"
)

annotation_path = (
    VALIDATED_DIR /
    "02_primary_candidate_raw_annotations.csv"
)

save_csv(
    text_path,
    candidate[
        [
            "requirementID",
            "requirementText"
        ]
    ]
)

save_csv(
    annotation_path,
    candidate[
        [
            column for column in RAW_COLUMNS
            if column != "requirementText"
        ]
    ]
)

# ============================================================
# 13. EXPORT ROUND-TRIP VALIDATION
# ============================================================

log("\n12. EXPORT ROUND-TRIP VALIDATION")
log("-" * 80)

export_checks = []

export_populations = {
    primary_path: primary_mask,

    defect_population_path:
        POPULATIONS["quality_assessed_nonpilot"],

    pilot_inclusive_path:
        POPULATIONS["product_quality"]
}

for path, mask in export_populations.items():

    original_subset = df.loc[
        mask, RAW_COLUMNS
    ].reset_index(drop=True)

    exported = read_csv(path)

    assert list(exported.columns) == RAW_COLUMNS
    assert exported["requirementID"].is_unique

    pd.testing.assert_frame_equal(
        original_subset,
        exported,
        check_dtype=False
    )

    export_checks.append({
        "file": path.name,
        "records": len(exported),
        "projects": exported["projectID"].nunique(),
        "sha256": sha256(path),
        "raw_value_preservation": "PASS"
    })

    log(
        f"PASS | {path.name} | "
        f"Records={len(exported)}"
    )

text_export = read_csv(text_path)
annotation_export = read_csv(annotation_path)

reconstructed = text_export.merge(
    annotation_export,
    on="requirementID",
    validate="one_to_one",
    sort=False
)

reconstructed = reconstructed[RAW_COLUMNS]

pd.testing.assert_frame_equal(
    reconstructed.reset_index(drop=True),
    candidate[RAW_COLUMNS].reset_index(drop=True),
    check_dtype=False
)

log("Separated text and annotation reconstruction: PASS")

assert sha256(DATASET) == dataset_hash

log("Original validated source unchanged: PASS")

# ============================================================
# 14. SAVE ANALYTICAL TABLES
# ============================================================

audit_columns = [
    "requirementID",
    "projectID",
    "primary_population_status",
    "word_count",
    "character_count",
    "parent_cardinality",
    "child_cardinality",
    "historical_text_changed",
    "historical_text_unchanged",
    "normalized_duplicate_group",
    "has_normalized_duplicate",
    "has_duplicate_annotation_conflict"
]

for variable in QUALITY_COLUMNS:

    for suffix in PROVENANCE_FLAGS:

        audit_columns.append(
            f"audit_{variable}_{suffix}"
        )

tables = {
    "02_population_summary.csv":
        population_df,

    "02_population_membership.csv":
        population_membership,

    "02_population_exclusion_accounting.csv":
        exclusion_df,

    "02_annotation_sensitivity_summary.csv":
        sensitivity_summary,

    "02_sensitivity_population_membership.csv":
        sensitivity_membership,

    "02_additional_sensitivity_summary.csv":
        additional_summary,

    "02_population_label_support.csv":
        label_df,

    "02_field_availability_policy.csv":
        policy_df,

    "02_requirement_audit_metadata.csv":
        df[audit_columns],

    "02_export_validation.csv":
        export_checks
}

for filename, data in tables.items():

    save_csv(
        TABLE_DIR / filename,
        data
    )

# ============================================================
# 15. CANDIDATE POPULATION MANIFEST
# ============================================================

population_manifest = {
    "research_name": "DSHC",
    "phase": 3,
    "script": "02",
    "created_at": datetime.now().isoformat(),

    "source_dataset": str(
        DATASET.relative_to(ROOT)
    ),

    "source_dataset_sha256": dataset_hash,

    "primary_population": {
        "name": PRIMARY,
        "records": len(candidate),
        "projects": int(
            candidate["projectID"].nunique()
        ),
        "active_parent_labels": len(parents),
        "active_child_labels": len(children),
        "multilabel_child_records": int(
            candidate["child_cardinality"].gt(1).sum()
        ),
        "task_scope": (
            "Conditional hierarchical classification "
            "of known product-quality requirements"
        ),
        "eligibility": [
            "Quality-assessed record",
            "At least one released sub-characteristic",
            "Non-pilot record"
        ]
    },

    "alternative_defect_population": {
        "records": int(
            POPULATIONS[
                "quality_assessed_nonpilot"
            ].sum()
        ),
        "status": "CANDIDATE_ONLY",
        "restriction": (
            "Any future auxiliary training must respect "
            "outer test and calibration group boundaries."
        )
    },

    "populations": population_summary,

    "source_annotation_policy": (
        "Preserve current released raw values"
    ),

    "binary_polarities_approved": annotation[
        "all_binary_polarities_approved"
    ],

    "annotation_version_policy_finalized": annotation[
        "annotation_version_policy_finalized"
    ],

    "gold_annotations_operational_inputs": False,

    "raw_annotation_values_preserved": True,

    "population_candidates_constructed": True,
    "research_population_finalized": False,
    "target_encoding_finalized": False,

    "duplicates_removed": 0,
    "rare_labels_removed": 0,
    "source_records_removed": 0,
    "labels_modified": 0,

    "partitions_finalized": False,
    "experimental_protocol_finalized": False,
    "dataset_frozen": False,
    "modeling_approved": False,
    "model_training_performed": False,

    "exported_artifacts": [
        {
            "path": str(path.relative_to(ROOT)),
            "sha256": sha256(path)
        }
        for path in SAVED
    ]
}

manifest_path = (
    VALIDATED_DIR /
    "02_research_population_manifest.json"
)

manifest_path.write_text(
    json.dumps(
        population_manifest,
        indent=2,
        ensure_ascii=False,
        allow_nan=False
    ),
    encoding="utf-8"
)

SAVED.append(manifest_path)

# ============================================================
# 16. FINAL SUMMARY
# ============================================================

log("\n" + "=" * 80)
log("02 | FINAL RESEARCH POPULATION SUMMARY")
log("=" * 80)

log(
    population_df[
        [
            "population",
            "records",
            "projects",
            "active_parent_labels",
            "active_child_labels",
            "multilabel_child_records"
        ]
    ].to_string(index=False)
)

log("\nPRIMARY CANDIDATE PROFILE")

log(f"Records                  : {len(candidate)}")
log(
    f"Projects                 : "
    f"{candidate['projectID'].nunique()}"
)
log(f"Parent labels            : {len(parents)}")
log(f"Child labels             : {len(children)}")

log(
    f"Multilabel child records : "
    f"{candidate['child_cardinality'].gt(1).sum()}"
)

log(
    f"Duplicate-affected rows  : "
    f"{candidate['has_normalized_duplicate'].sum()}"
)

log(
    f"Conflict-affected rows   : "
    f"{candidate['has_duplicate_annotation_conflict'].sum()}"
)

log("\nRESEARCH STATUS")

log("Population construction       : COMPLETED")
log("Final population approval     : PENDING")
log("Raw annotation preservation   : PASS")
log("Binary polarity approval      : PENDING")
log("Annotation version policy     : PROPOSED")
log("Hierarchy target encoding     : PENDING")
log("Duplicate handling            : PENDING")
log("Partition freeze              : PENDING")
log("Dataset freeze                : PENDING")
log("Source records removed        : 0")
log("Labels modified               : 0")
log("Model training                : NO")
log("Modeling approval             : PENDING")

report_path = (
    REPORT_DIR /
    "02_research_population_construction_report.txt"
)

log("\nSAVED OUTPUTS")
log("-" * 80)

for path in SAVED + [report_path]:

    log(str(path.relative_to(ROOT)))

log("\n" + "=" * 80)
log("02 | RESEARCH POPULATION CONSTRUCTION COMPLETED")
log("=" * 80)

report_path.write_text(
    "\n".join(REPORT) + "\n",
    encoding="utf-8"
)
