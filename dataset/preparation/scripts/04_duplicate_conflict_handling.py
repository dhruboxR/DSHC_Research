from pathlib import Path
from datetime import datetime
from itertools import combinations
from collections import defaultdict

import hashlib
import json
import re
import unicodedata

import pandas as pd
import numpy as np

# ============================================================
# DSHC RESEARCH
# PHASE 3 | DATASET PREPARATION
# 04 | DUPLICATE AND ANNOTATION CONFLICT HANDLING
# ============================================================

ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"

EXP = ROOT / "dataset/exploration/outputs"
PREP = ROOT / "dataset/preparation/outputs"

REPORT_DIR = PREP / "reports"
TABLE_DIR = PREP / "tables"
VALIDATED_DIR = PREP / "validated"

SOURCE = EXP / "validated/Promise++_utf8_candidate.csv"

PRIMARY = (
    VALIDATED_DIR /
    "02_primary_population_candidate.csv"
)

DEFECT_POPULATION = (
    VALIDATED_DIR /
    "02_defect_population_candidate.csv"
)

PILOT_INCLUSIVE = (
    VALIDATED_DIR /
    "02_pilot_inclusive_population_candidate.csv"
)

INITIALIZATION = (
    VALIDATED_DIR /
    "00_phase3_initialization_manifest.json"
)

POPULATION_MANIFEST = (
    VALIDATED_DIR /
    "02_research_population_manifest.json"
)

ENCODING_MANIFEST = (
    VALIDATED_DIR /
    "03_hierarchical_target_encoding_manifest.json"
)

DUPLICATE_GROUPS = (
    EXP / "tables/09_duplicate_groups.csv"
)

DUPLICATE_RECORDS = (
    EXP / "tables/09_duplicate_records.csv"
)

NEAR_PAIRS = (
    EXP / "tables/09_near_duplicate_candidates.csv"
)

PREVIOUS_GROUPS = (
    EXP / "tables/09_leakage_group_assignments.csv"
)

REFERENCE_GROUPS = (
    EXP / "tables/12_reference_leakage_groups.csv"
)

SIMILARITY_THRESHOLD = 0.85

CLASSIFICATION_FIELDS = [
    "characteristic",
    "subCharacteristic"
]

DEFECT_FIELDS = [
    "isConforming",
    "isAtomic",
    "isAmbiguous"
]

OTHER_ANNOTATIONS = [
    "_OriginalClass_",
    "requirementType",
    "constraintCategory",
    "hasQualityProperty"
]

ANNOTATION_FIELDS = (
    CLASSIFICATION_FIELDS
    + DEFECT_FIELDS
    + OTHER_ANNOTATIONS
)

MULTILABEL_FIELDS = {
    "characteristic",
    "subCharacteristic",
    "requirementType",
    "constraintCategory"
}

REPORT = []
SAVED = []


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


def save_csv(path, data):

    if not isinstance(data, pd.DataFrame):
        data = pd.DataFrame(data)

    data.to_csv(
        path,
        index=False,
        encoding="utf-8"
    )

    SAVED.append(path)


def normalize_text(text):

    text = unicodedata.normalize("NFC", text)
    text = text.casefold()

    return re.sub(r"\s+", " ", text).strip()


def canonical_label(value):

    return "; ".join(sorted({
        token.strip()
        for token in value.split(";")
        if token.strip()
    }))


def bool_column(series):

    values = series.str.strip().str.lower()

    if not values.isin(["true", "false"]).all():
        raise ValueError(
            f"Invalid Boolean values: {series.name}"
        )

    return values.eq("true")


# ============================================================
# UNION-FIND FOR CONNECTED PROJECT GROUPS
# ============================================================

class UnionFind:

    def __init__(self, items):

        self.parent = {
            item: item for item in items
        }

    def find(self, item):

        if self.parent[item] != item:

            self.parent[item] = self.find(
                self.parent[item]
            )

        return self.parent[item]

    def union(self, a, b):

        root_a = self.find(a)
        root_b = self.find(b)

        if root_a != root_b:

            first, second = sorted([
                root_a, root_b
            ])

            self.parent[second] = first


log("=" * 80)
log("DSHC RESEARCH")
log("PHASE 3 | DATASET PREPARATION")
log("04 | DUPLICATE AND ANNOTATION CONFLICT HANDLING")
log("=" * 80)

log(f"Execution time: {datetime.now().isoformat()}")

# ============================================================
# 1. INHERITED ARTIFACT INTEGRITY
# ============================================================

log("\n1. INHERITED ARTIFACT INTEGRITY")
log("-" * 80)

initialization = read_json(INITIALIZATION)
population = read_json(POPULATION_MANIFEST)
encoding = read_json(ENCODING_MANIFEST)

source_hash = sha256(SOURCE)

assert source_hash == initialization[
    "source_dataset_sha256"
]

assert source_hash == population[
    "source_dataset_sha256"
]

assert source_hash == encoding[
    "source_dataset_sha256"
]

for manifest, key in [
    (initialization, "source_inventory"),
    (population, "exported_artifacts"),
    (encoding, "exported_artifacts")
]:

    for artifact in manifest[key]:

        path = ROOT / artifact["path"]

        if sha256(path) != artifact["sha256"]:

            raise ValueError(
                f"Inherited artifact changed: {path}"
            )

df = read_csv(SOURCE)

primary = read_csv(PRIMARY)
defect_population = read_csv(DEFECT_POPULATION)
pilot_inclusive = read_csv(PILOT_INCLUSIVE)

assert len(df) == 3650
assert len(primary) == 1726
assert len(defect_population) == 3281
assert len(pilot_inclusive) == 1861

assert df["requirementID"].is_unique

for data in [
    primary,
    defect_population,
    pilot_inclusive
]:

    assert data["requirementID"].is_unique

    assert set(data["requirementID"]).issubset(
        df["requirementID"]
    )

log("Inherited artifact integrity: PASS")
log("Source checksum: PASS")

RAW_COLUMNS = list(df.columns)

df["normalized_text"] = (
    df["requirementText"].apply(normalize_text)
)

primary_ids = set(primary["requirementID"])

defect_ids = set(
    defect_population["requirementID"]
)

pilot_inclusive_ids = set(
    pilot_inclusive["requirementID"]
)

df["primary_member"] = (
    df["requirementID"].isin(primary_ids)
)

df["defect_population_member"] = (
    df["requirementID"].isin(defect_ids)
)

df["pilot_inclusive_member"] = (
    df["requirementID"].isin(pilot_inclusive_ids)
)

# ============================================================
# 2. RECONSTRUCT NORMALIZED DUPLICATE GROUPS
# ============================================================

log("\n2. NORMALIZED DUPLICATE GROUP VERIFICATION")
log("-" * 80)

duplicate_groups = read_csv(DUPLICATE_GROUPS)

duplicate_groups = duplicate_groups.loc[
    duplicate_groups["mode"].eq("normalized")
].copy()

duplicate_records = read_csv(DUPLICATE_RECORDS)

duplicate_records = duplicate_records.loc[
    duplicate_records["mode"].eq("normalized")
].copy()

assert duplicate_groups["group_id"].is_unique
assert duplicate_records["requirementID"].is_unique

assert len(duplicate_groups) == 87
assert len(duplicate_records) == 174

recomputed_groups = {
    frozenset(group["requirementID"])
    for _, group in df.groupby("normalized_text")
    if len(group) > 1
}

inherited_groups = {
    frozenset(group["requirementID"])
    for _, group in duplicate_records.groupby("group_id")
}

assert recomputed_groups == inherited_groups

duplicate_map = duplicate_records.set_index(
    "requirementID"
)["group_id"]

df["duplicate_group"] = (
    df["requirementID"]
    .map(duplicate_map)
    .fillna("")
)

df["has_duplicate"] = df[
    "duplicate_group"
].ne("")

assert df["has_duplicate"].sum() == 174

log(f"Normalized duplicate groups: {len(recomputed_groups)}")
log(f"Affected records: {df['has_duplicate'].sum()}")
log("Duplicate reconstruction: PASS")

# ============================================================
# 3. TASK-SPECIFIC ANNOTATION CONFLICT ANALYSIS
# ============================================================

log("\n3. TASK-SPECIFIC ANNOTATION CONFLICT ANALYSIS")
log("-" * 80)

labels = df[ANNOTATION_FIELDS].copy()

for column in ANNOTATION_FIELDS:

    if column in MULTILABEL_FIELDS:

        labels[column] = labels[column].apply(
            canonical_label
        )

    else:

        labels[column] = labels[column].str.strip()

POPULATIONS = {
    "full_corpus": pd.Series(True, index=df.index),

    "primary":
        df["primary_member"],

    "alternative_defect":
        df["defect_population_member"],

    "pilot_inclusive":
        df["pilot_inclusive_member"]
}

conflict_events = []
group_profiles = []
population_profiles = []

conflict_ids = {}

for name, population_mask in POPULATIONS.items():

    subset = df.loc[
        population_mask & df["has_duplicate"]
    ]

    classification_conflict_groups = set()
    defect_conflict_groups = set()
    any_conflict_groups = set()
    applicability_groups = set()

    field_conflict_groups = {
        field: set()
        for field in ANNOTATION_FIELDS
    }

    internal_duplicate_groups = 0
    internal_duplicate_records = 0

    for group_id, group in subset.groupby(
        "duplicate_group"
    ):

        if len(group) < 2:
            continue

        internal_duplicate_groups += 1
        internal_duplicate_records += len(group)

        classification_conflict = False
        defect_conflict = False

        conflicting_fields = []
        applicability_fields = []

        for field in ANNOTATION_FIELDS:

            values = labels.loc[
                group.index, field
            ]

            nonblank = values[values.ne("")]

            conflict = nonblank.nunique() > 1

            applicability_difference = (
                values.eq("").any()
                and values.ne("").any()
            )

            if conflict:

                conflicting_fields.append(field)

                field_conflict_groups[field].add(
                    group_id
                )

                any_conflict_groups.add(group_id)

                if field in CLASSIFICATION_FIELDS:

                    classification_conflict = True

                if field in DEFECT_FIELDS:

                    defect_conflict = True

            if applicability_difference:

                applicability_fields.append(field)
                applicability_groups.add(group_id)

            if conflict or applicability_difference:

                conflict_events.append({
                    "population": name,
                    "duplicate_group": group_id,
                    "field": field,
                    "records": len(group),
                    "projects": group["projectID"].nunique(),
                    "substantive_conflict": conflict,
                    "applicability_difference": (
                        applicability_difference
                    ),
                    "observed_values": json.dumps(
                        values.value_counts().to_dict(),
                        ensure_ascii=False
                    ),
                    "requirementIDs": "; ".join(
                        group["requirementID"]
                    )
                })

        if classification_conflict:

            classification_conflict_groups.add(
                group_id
            )

        if defect_conflict:

            defect_conflict_groups.add(group_id)

        group_profiles.append({
            "population": name,
            "duplicate_group": group_id,
            "records": len(group),
            "projects": group["projectID"].nunique(),
            "classification_conflict": (
                classification_conflict
            ),
            "defect_conflict": defect_conflict,
            "any_annotation_conflict": bool(
                conflicting_fields
            ),
            "conflicting_fields": "; ".join(
                conflicting_fields
            ),
            "applicability_fields": "; ".join(
                applicability_fields
            )
        })

    conflict_ids[name] = {
        "classification": classification_conflict_groups,
        "defect": defect_conflict_groups,
        "any": any_conflict_groups,
        "applicability": applicability_groups,
        "by_field": field_conflict_groups
    }

    result = {
        "population": name,
        "population_records": int(population_mask.sum()),
        "globally_duplicate_affected_records": len(subset),
        "internal_duplicate_groups": internal_duplicate_groups,
        "internal_duplicate_records": internal_duplicate_records,
        "classification_conflict_groups": len(
            classification_conflict_groups
        ),
        "defect_conflict_groups": len(
            defect_conflict_groups
        ),
        "any_annotation_conflict_groups": len(
            any_conflict_groups
        ),
        "applicability_difference_groups": len(
            applicability_groups
        )
    }

    for field in ANNOTATION_FIELDS:

        result[f"{field}_conflict_groups"] = len(
            field_conflict_groups[field]
        )

    population_profiles.append(result)

    log(f"\nPopulation: {name}")

    for key, value in result.items():

        if key != "population":

            log(f"  {key:42s}: {value}")

population_profile_df = pd.DataFrame(
    population_profiles
)

assert len(
    conflict_ids["full_corpus"]["any"]
) == 47

# ============================================================
# 4. REQUIREMENT-LEVEL CONFLICT FLAGS
# ============================================================

log("\n4. REQUIREMENT-LEVEL CONFLICT FLAGS")
log("-" * 80)

for population_name, categories in conflict_ids.items():

    population_mask = POPULATIONS[population_name]

    for category in [
        "classification",
        "defect",
        "any",
        "applicability"
    ]:

        column = (
            f"{population_name}_{category}_conflict"
        )

        df[column] = (
            population_mask
            & df["duplicate_group"].isin(
                categories[category]
            )
        )

    for field, groups in categories["by_field"].items():

        column = (
            f"{population_name}_{field}_conflict"
        )

        df[column] = (
            population_mask
            & df["duplicate_group"].isin(groups)
        )

primary_flags = df.loc[
    df["primary_member"]
].copy()

assert primary_flags["has_duplicate"].sum() == 86

assert primary_flags[
    "full_corpus_any_conflict"
].sum() == 50

log("Primary records affected by global duplicates: 86")
log("Primary records affected by global conflicts: 50")

log(
    "Primary internal classification conflict records: "
    f"{primary_flags['primary_classification_conflict'].sum()}"
)

log(
    "Primary internal defect conflict records: "
    f"{primary_flags['primary_defect_conflict'].sum()}"
)

# ============================================================
# 5. NEAR-DUPLICATE CANDIDATE VERIFICATION
# ============================================================

log("\n5. NEAR-DUPLICATE CANDIDATES")
log("-" * 80)

near_pairs = read_csv(NEAR_PAIRS)

near_pairs["cosine_similarity"] = pd.to_numeric(
    near_pairs["cosine_similarity"],
    errors="raise"
)

source_index = df.set_index("requirementID")

pair_a = near_pairs["requirementID_a"]
pair_b = near_pairs["requirementID_b"]

assert set(pair_a).issubset(source_index.index)
assert set(pair_b).issubset(source_index.index)

assert pair_a.ne(pair_b).all()

assert np.array_equal(
    source_index.loc[pair_a, "projectID"].to_numpy(),
    near_pairs["projectID_a"].to_numpy()
)

assert np.array_equal(
    source_index.loc[pair_b, "projectID"].to_numpy(),
    near_pairs["projectID_b"].to_numpy()
)

near_pairs["cross_project_verified"] = (
    near_pairs["projectID_a"]
    .ne(near_pairs["projectID_b"])
)

assert near_pairs[
    "cross_project_verified"
].equals(
    bool_column(near_pairs["cross_project"])
)

assert len(near_pairs) == 90

selected_pairs = near_pairs.loc[
    near_pairs["cross_project_verified"]
    & near_pairs["cosine_similarity"].ge(
        SIMILARITY_THRESHOLD - 1e-10
    )
].copy()

assert len(selected_pairs) == 20

selected_pairs["both_primary"] = (
    selected_pairs["requirementID_a"].isin(primary_ids)
    & selected_pairs["requirementID_b"].isin(primary_ids)
)

selected_pairs["review_status"] = (
    "LEXICAL_CANDIDATE_NOT_SEMANTICALLY_VERIFIED"
)

log(f"All near-duplicate candidates: {len(near_pairs)}")

log(
    f"Cross-project candidates at {SIMILARITY_THRESHOLD}: "
    f"{len(selected_pairs)}"
)

log(
    "Cross-project pairs entirely within primary population: "
    f"{selected_pairs['both_primary'].sum()}"
)

# ============================================================
# 6. CONSERVATIVE LEAKAGE GROUP CONSTRUCTION
# ============================================================

log("\n6. CONSERVATIVE LEAKAGE GROUP CONSTRUCTION")
log("-" * 80)

projects = sorted(df["projectID"].unique())

uf = UnionFind(projects)

edge_records = []

# A. Normalized duplicate connections

for group_id, group in df.loc[
    df["has_duplicate"]
].groupby("duplicate_group"):

    members = sorted(group["projectID"].unique())

    for a, b in combinations(members, 2):

        uf.union(a, b)

        edge_records.append({
            "project_a": a,
            "project_b": b,
            "source": "NORMALIZED_DUPLICATE",
            "evidence_id": group_id
        })

# B. High-similarity lexical connections

for _, row in selected_pairs.iterrows():

    a = row["projectID_a"]
    b = row["projectID_b"]

    uf.union(a, b)

    edge_records.append({
        "project_a": a,
        "project_b": b,
        "source": "NEAR_DUPLICATE_CANDIDATE",
        "evidence_id": (
            f"{row['requirementID_a']};"
            f"{row['requirementID_b']}"
        )
    })


def component_sets(union_find):

    components = defaultdict(set)

    for project in projects:

        components[
            union_find.find(project)
        ].add(project)

    return {
        frozenset(members)
        for members in components.values()
    }


recomputed_components = component_sets(uf)

log(
    "Normalized plus near-duplicate components: "
    f"{len(recomputed_components)}"
)

assert len(recomputed_components) == 78

previous = read_csv(PREVIOUS_GROUPS)

previous = previous.loc[
    previous["scenario"].eq(
        "normalized_plus_near_085"
    )
]

assert previous["projectID"].is_unique
assert set(previous["projectID"]) == set(projects)

previous_components = {
    frozenset(group["projectID"])
    for _, group in previous.groupby("leakage_group")
}

assert recomputed_components == previous_components

log("Phase 2 grouping reconstruction: PASS")

# C. Include the authors' reference leakage groups.

reference = read_csv(REFERENCE_GROUPS)

assert reference["RequirementID"].is_unique

assert set(reference["RequirementID"]) == set(
    df["requirementID"]
)

assert np.array_equal(
    source_index.loc[
        reference["RequirementID"], "projectID"
    ].to_numpy(),
    reference["ProjectID"].to_numpy()
)

assert reference["leakage_group"].str.strip().ne("").all()

for group_id, group in reference.groupby(
    "leakage_group"
):

    members = sorted(group["ProjectID"].unique())

    for a, b in combinations(members, 2):

        uf.union(a, b)

        edge_records.append({
            "project_a": a,
            "project_b": b,
            "source": "AUTHOR_REFERENCE_GROUP",
            "evidence_id": group_id
        })

combined_components = component_sets(uf)

ordered_components = sorted(
    [sorted(group) for group in combined_components],
    key=lambda group: (-len(group), group)
)

project_mapping = {}

for number, members in enumerate(
    ordered_components,
    start=1
):

    group_id = f"DSHC_G{number:03d}"

    for project in members:

        project_mapping[project] = group_id

df["leakage_group"] = (
    df["projectID"].map(project_mapping)
)

assert df["leakage_group"].notna().all()

log(
    "Author reference groups: "
    f"{reference['leakage_group'].nunique()}"
)

log(
    "Combined conservative components: "
    f"{len(combined_components)}"
)

log(
    "Additional component merges from reference groups: "
    f"{len(recomputed_components) - len(combined_components)}"
)

# ============================================================
# 7. LEAKAGE GROUP VALIDATION
# ============================================================

log("\n7. LEAKAGE GROUP VALIDATION")
log("-" * 80)

group_by_requirement = df.set_index(
    "requirementID"
)["leakage_group"]

project_violations = int(
    df.groupby("projectID")["leakage_group"]
    .nunique().gt(1).sum()
)

duplicate_violations = int(
    df.loc[df["has_duplicate"]]
    .groupby("duplicate_group")["leakage_group"]
    .nunique().gt(1).sum()
)

near_violations = sum(
    group_by_requirement[a] != group_by_requirement[b]
    for a, b in zip(
        selected_pairs["requirementID_a"],
        selected_pairs["requirementID_b"]
    )
)

reference["dshc_group"] = (
    reference["RequirementID"]
    .map(group_by_requirement)
)

reference_violations = int(
    reference.groupby("leakage_group")["dshc_group"]
    .nunique().gt(1).sum()
)

checks = {
    "project_group_violations": project_violations,
    "normalized_duplicate_violations": duplicate_violations,
    "near_duplicate_candidate_violations": int(near_violations),
    "reference_group_violations": reference_violations
}

for name, value in checks.items():

    log(f"{name:42s}: {value}")

assert all(value == 0 for value in checks.values())

log("Combined leakage group validation: PASS")

# ============================================================
# 8. COMPONENT POPULATION SUPPORT
# ============================================================

log("\n8. COMPONENT POPULATION SUPPORT")
log("-" * 80)

component_profiles = []

for group_id, group in df.groupby("leakage_group"):

    component_profiles.append({
        "leakage_group": group_id,
        "projects": group["projectID"].nunique(),
        "records": len(group),
        "primary_records": int(
            group["primary_member"].sum()
        ),
        "alternative_defect_records": int(
            group["defect_population_member"].sum()
        ),
        "pilot_inclusive_records": int(
            group["pilot_inclusive_member"].sum()
        ),
        "projectIDs": "; ".join(
            sorted(group["projectID"].unique())
        )
    })

component_df = pd.DataFrame(
    component_profiles
).sort_values("records", ascending=False)

log(
    component_df.head(10).to_string(index=False)
)

component_summary = []

for name, mask in POPULATIONS.items():

    subset = df.loc[mask]

    sizes = subset["leakage_group"].value_counts()

    shares = sizes / sizes.sum()

    result = {
        "population": name,
        "records": len(subset),
        "projects": subset["projectID"].nunique(),
        "components": len(sizes),
        "largest_component_records": int(sizes.max()),
        "largest_component_pct": float(
            100 * shares.max()
        ),
        "effective_components_by_size": float(
            1 / (shares ** 2).sum()
        )
    }

    component_summary.append(result)

log(
    pd.DataFrame(component_summary)
    .round(4)
    .to_string(index=False)
)

# ============================================================
# 9. DUPLICATE SENSITIVITY POPULATIONS
# ============================================================

log("\n9. DUPLICATE SENSITIVITY POPULATIONS")
log("-" * 80)

primary_flags = df.loc[
    df["primary_member"]
].copy()

# These subsets are diagnostic alternatives.
# The primary candidate retains all released records.

sensitivity = primary_flags[
    ["requirementID", "projectID", "leakage_group"]
].copy()

SCOPES = {
    "all_primary": pd.Series(
        True, index=primary_flags.index
    ),

    "exclude_global_duplicate_records": (
        ~primary_flags["has_duplicate"]
    ),

    "exclude_global_annotation_conflicts": (
        ~primary_flags["full_corpus_any_conflict"]
    ),

    "exclude_internal_classification_conflicts": (
        ~primary_flags["primary_classification_conflict"]
    ),

    "exclude_internal_defect_conflicts": (
        ~primary_flags["primary_defect_conflict"]
    ),

    "exclude_global_classification_conflicts": (
        ~primary_flags["full_corpus_classification_conflict"]
    )
}

for variable in DEFECT_FIELDS:

    SCOPES[f"exclude_global_{variable}_conflicts"] = (
        ~primary_flags[f"full_corpus_{variable}_conflict"]
    )

# Deterministic single representative per normalized
# text within the primary population.
#
# No label information is used to select representatives.

representative_ids = set(
    primary_flags.sort_values("requirementID")
    .drop_duplicates(
        subset="normalized_text",
        keep="first"
    )["requirementID"]
)

SCOPES["one_record_per_normalized_text"] = (
    primary_flags["requirementID"]
    .isin(representative_ids)
)

sensitivity_summary = []
sensitivity_label_support = []

for name, mask in SCOPES.items():

    sensitivity[name] = mask

    subset = primary_flags.loc[mask]

    result = {
        "scope": name,
        "records": len(subset),
        "excluded_primary_records": (
            len(primary_flags) - len(subset)
        ),
        "projects": subset["projectID"].nunique(),
        "components": subset["leakage_group"].nunique()
    }

    sensitivity_summary.append(result)

    log(
        f"{name:45s} | "
        f"N={len(subset):4d} | "
        f"Projects={result['projects']:2d}"
    )

    for level, field in [
        ("parent", "characteristic"),
        ("child", "subCharacteristic")
    ]:

        universe = sorted({
            label.strip()
            for value in primary_flags[field]
            for label in value.split(";")
            if label.strip()
        })

        for label in universe:

            positive = subset[field].apply(
                lambda value: label in {
                    item.strip()
                    for item in value.split(";")
                    if item.strip()
                }
            )

            sensitivity_label_support.append({
                "scope": name,
                "level": level,
                "label": label,
                "support": int(positive.sum()),
                "projects": subset.loc[
                    positive, "projectID"
                ].nunique()
            })

assert sensitivity[
    "exclude_global_duplicate_records"
].sum() == 1640

assert sensitivity[
    "exclude_global_annotation_conflicts"
].sum() == 1676

# ============================================================
# 10. PROPOSED CONFLICT HANDLING POLICY
# ============================================================

log("\n10. PROPOSED CONFLICT HANDLING POLICY")
log("-" * 80)

policy = [
    {
        "component": "Primary population",
        "decision": "RETAIN_ALL_RELEASED_RECORDS",
        "rationale": (
            "Preserve released annotations and avoid "
            "unjustified deletion of rare categories."
        )
    },
    {
        "component": "Normalized duplicates",
        "decision": "KEEP_IN_SAME_LEAKAGE_COMPONENT",
        "rationale": (
            "Prevent identical normalized text from "
            "crossing experimental partitions."
        )
    },
    {
        "component": "Near duplicates",
        "decision": "CONSERVATIVE_GROUPING",
        "rationale": (
            "Control detected lexical overlap without "
            "assuming semantic equivalence."
        )
    },
    {
        "component": "Conflicting annotations",
        "decision": "PRESERVE_RELEASED_VALUES",
        "rationale": (
            "Different project contexts may justify "
            "different annotations."
        )
    },
    {
        "component": "Classification conflicts",
        "decision": "TASK_SPECIFIC_SENSITIVITY",
        "rationale": (
            "Evaluate sensitivity to conflicting "
            "parent and child annotations."
        )
    },
    {
        "component": "Defect conflicts",
        "decision": "VARIABLE_SPECIFIC_SENSITIVITY",
        "rationale": (
            "Distinguish disagreements in each "
            "specification defect annotation."
        )
    },
    {
        "component": "Duplicate removal",
        "decision": "SENSITIVITY_ONLY",
        "rationale": (
            "Compare results on reduced populations "
            "without changing primary annotations."
        )
    },
    {
        "component": "Auxiliary defect training",
        "decision": "SHARED_LEAKAGE_GROUP_BOUNDARIES",
        "rationale": (
            "Prevent auxiliary training on records "
            "related to held-out projects."
        )
    },
    {
        "component": "Audit metadata",
        "decision": "NOT_OPERATIONAL_INPUT",
        "rationale": (
            "Gold-derived conflict flags and leakage "
            "groups must not become predictive features."
        )
    }
]

for item in policy:

    log(
        f"{item['component']:30s}: "
        f"{item['decision']}"
    )

# ============================================================
# 11. SAVE PREPARATION ARTIFACTS
# ============================================================

log("\n11. SAVE PREPARATION ARTIFACTS")
log("-" * 80)

group_mapping_df = pd.DataFrame([
    {
        "projectID": project,
        "leakage_group": group
    }
    for project, group in sorted(
        project_mapping.items()
    )
])

requirement_mapping = df[
    ["requirementID", "projectID", "leakage_group"]
].copy()

flag_columns = [
    column for column in df.columns
    if column.endswith("_conflict")
]

audit_columns = [
    "requirementID",
    "projectID",
    "duplicate_group",
    "has_duplicate",
    "primary_member",
    "defect_population_member",
    "pilot_inclusive_member",
    "leakage_group",
    *flag_columns
]

tables = {
    "04_task_specific_conflict_events.csv":
        conflict_events,

    "04_duplicate_group_profiles.csv":
        group_profiles,

    "04_population_conflict_summary.csv":
        population_profile_df,

    "04_requirement_duplicate_conflict_flags.csv":
        df[audit_columns],

    "04_near_duplicate_review_candidates.csv":
        selected_pairs,

    "04_leakage_connection_evidence.csv":
        edge_records,

    "04_leakage_component_profiles.csv":
        component_df,

    "04_leakage_population_summary.csv":
        component_summary,

    "04_duplicate_sensitivity_summary.csv":
        sensitivity_summary,

    "04_duplicate_sensitivity_label_support.csv":
        sensitivity_label_support,

    "04_duplicate_handling_policy.csv":
        policy
}

for filename, data in tables.items():

    save_csv(
        TABLE_DIR / filename,
        data
    )

save_csv(
    VALIDATED_DIR / "04_project_leakage_groups.csv",
    group_mapping_df
)

save_csv(
    VALIDATED_DIR / "04_requirement_leakage_groups.csv",
    requirement_mapping
)

save_csv(
    TABLE_DIR / "04_duplicate_sensitivity_membership.csv",
    sensitivity
)

# Preserve the exact primary population and its raw values.

retained = df.loc[
    df["primary_member"],
    RAW_COLUMNS
].copy()

retained_path = (
    VALIDATED_DIR /
    "04_primary_population_retained.csv"
)

save_csv(retained_path, retained)

exported = read_csv(retained_path)

pd.testing.assert_frame_equal(
    primary.reset_index(drop=True),
    exported.reset_index(drop=True),
    check_dtype=False
)

assert len(exported) == 1726

assert sha256(SOURCE) == source_hash

log("Primary population preservation: PASS")
log("Source checksum preservation: PASS")

# ============================================================
# 12. SAVE DUPLICATE HANDLING MANIFEST
# ============================================================

manifest = {
    "research_name": "DSHC",
    "phase": 3,
    "script": "04",

    "created_at": datetime.now().isoformat(),

    "source_dataset_sha256": source_hash,

    "primary_records": len(exported),

    "primary_projects": int(
        exported["projectID"].nunique()
    ),

    "normalized_duplicate_groups": 87,

    "normalized_duplicate_records": 174,

    "global_annotation_conflict_groups": 47,

    "near_duplicate_similarity_threshold": (
        SIMILARITY_THRESHOLD
    ),

    "cross_project_near_duplicate_candidates": (
        len(selected_pairs)
    ),

    "phase2_component_count": (
        len(recomputed_components)
    ),

    "combined_component_count": (
        len(combined_components)
    ),

    "reference_group_constraints_included": True,

    "leakage_group_validation": checks,

    "population_support": component_summary,

    "primary_policy": (
        "Retain all released primary candidate records"
    ),

    "conflict_handling_policy": policy,

    "near_duplicate_semantic_equivalence_verified": False,

    "duplicate_handling_policy_finalized": False,

    "leakage_group_candidates_constructed": True,

    "partitions_finalized": False,

    "binary_polarities_approved": encoding[
        "binary_polarities_approved"
    ],

    "source_records_removed": 0,
    "primary_records_removed": 0,
    "labels_modified": 0,
    "rare_labels_removed": 0,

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
    "04_duplicate_conflict_handling_manifest.json"
)

manifest_path.write_text(
    json.dumps(
        manifest,
        indent=2,
        ensure_ascii=False,
        allow_nan=False
    ),
    encoding="utf-8"
)

SAVED.append(manifest_path)

# ============================================================
# 13. FINAL SUMMARY
# ============================================================

log("\n" + "=" * 80)
log("04 | FINAL DUPLICATE AND CONFLICT HANDLING SUMMARY")
log("=" * 80)

log(f"Source requirements          : {len(df)}")
log(f"Primary retained records     : {len(exported)}")
log(f"Normalized duplicate groups  : 87")
log(f"Global conflict groups       : 47")
log(f"Near-duplicate threshold     : {SIMILARITY_THRESHOLD}")
log(f"Phase 2 leakage components   : {len(recomputed_components)}")
log(f"Combined leakage components  : {len(combined_components)}")

log("\nTASK-SPECIFIC CONFLICT SUMMARY")

log(
    population_profile_df[
        [
            "population",
            "internal_duplicate_groups",
            "classification_conflict_groups",
            "defect_conflict_groups",
            "any_annotation_conflict_groups"
        ]
    ].to_string(index=False)
)

log("\nSENSITIVITY POPULATION SUMMARY")

log(
    pd.DataFrame(sensitivity_summary)
    .to_string(index=False)
)

log("\nLEAKAGE VALIDATION")

for name, value in checks.items():

    log(f"{name:42s}: {value}")

log("\nRESEARCH STATUS")

log("Duplicate reconstruction          : PASS")
log("Task-specific conflict assessment : COMPLETED")
log("Combined leakage grouping         : PASS")
log("Duplicate handling policy         : PROPOSED")
log("Near-duplicate semantic review    : PENDING")
log("Primary population preservation   : PASS")
log("Final partition construction      : PENDING")
log("Binary polarity approval          : PENDING")
log("Dataset freeze                    : PENDING")
log("Modeling approval                 : PENDING")
log("Model training                    : NO")
log("Source records removed            : 0")
log("Primary records removed           : 0")
log("Labels modified                   : 0")

report_path = (
    REPORT_DIR /
    "04_duplicate_conflict_handling_report.txt"
)

log("\nSAVED OUTPUTS")
log("-" * 80)

for path in SAVED + [report_path]:

    log(str(path.relative_to(ROOT)))

log("\n" + "=" * 80)
log("04 | DUPLICATE AND CONFLICT HANDLING COMPLETED")
log("=" * 80)

report_path.write_text(
    "\n".join(REPORT) + "\n",
    encoding="utf-8"
)
