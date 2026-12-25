from pathlib import Path
from datetime import datetime

import hashlib
import json

import pandas as pd
import numpy as np

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

# ============================================================
# DSHC RESEARCH
# PHASE 3 | DATASET PREPARATION
# 03 | HIERARCHICAL TAXONOMY AND TARGET ENCODING
# ============================================================

ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"

EXP = ROOT / "dataset/exploration/outputs"
PREP = ROOT / "dataset/preparation/outputs"

REPORT_DIR = PREP / "reports"
TABLE_DIR = PREP / "tables"
FIGURE_DIR = PREP / "figures"
VALIDATED_DIR = PREP / "validated"

SOURCE = (
    EXP / "validated/Promise++_utf8_candidate.csv"
)

TAXONOMY = (
    EXP / "tables/07_corrected_taxonomy_edges.csv"
)

INITIALIZATION = (
    VALIDATED_DIR /
    "00_phase3_initialization_manifest.json"
)

ANNOTATION_MANIFEST = (
    VALIDATED_DIR /
    "01_annotation_semantics_version_manifest.json"
)

POPULATION_MANIFEST = (
    VALIDATED_DIR /
    "02_research_population_manifest.json"
)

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


def save_json(path, data):

    path.write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
            allow_nan=False
        ),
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
log("DSHC RESEARCH")
log("PHASE 3 | DATASET PREPARATION")
log("03 | HIERARCHICAL TAXONOMY AND TARGET ENCODING")
log("=" * 80)

log(f"Execution time: {datetime.now().isoformat()}")

# ============================================================
# 1. INHERITED ARTIFACT INTEGRITY
# ============================================================

log("\n1. INHERITED ARTIFACT INTEGRITY")
log("-" * 80)

initialization = read_json(INITIALIZATION)
annotation = read_json(ANNOTATION_MANIFEST)
population = read_json(POPULATION_MANIFEST)

source_hash = sha256(SOURCE)

assert source_hash == initialization[
    "source_dataset_sha256"
]

assert source_hash == annotation["dataset_sha256"]

assert source_hash == population[
    "source_dataset_sha256"
]

assert population[
    "population_candidates_constructed"
] is True

for artifact in initialization["source_inventory"]:

    path = ROOT / artifact["path"]

    if sha256(path) != artifact["sha256"]:

        raise ValueError(
            f"Inherited exploration artifact changed: {path}"
        )

for artifact in population["exported_artifacts"]:

    path = ROOT / artifact["path"]

    if sha256(path) != artifact["sha256"]:

        raise ValueError(
            f"Population artifact changed: {path}"
        )

primary = read_csv(PRIMARY)
defect_population = read_csv(DEFECT_POPULATION)
pilot_inclusive = read_csv(PILOT_INCLUSIVE)

assert len(primary) == 1726
assert len(defect_population) == 3281
assert len(pilot_inclusive) == 1861

for dataset in [
    primary,
    defect_population,
    pilot_inclusive
]:

    assert dataset["requirementID"].is_unique

assert set(primary["requirementID"]).issubset(
    defect_population["requirementID"]
)

assert set(primary["requirementID"]).issubset(
    pilot_inclusive["requirementID"]
)

log("Inherited artifact integrity: PASS")
log("Source checksum: PASS")

log(f"Primary classification records: {len(primary)}")
log(f"Alternative defect records: {len(defect_population)}")
log(f"Pilot-inclusive records: {len(pilot_inclusive)}")

# ============================================================
# 2. DOCUMENTED HIERARCHICAL TAXONOMY
# ============================================================

log("\n2. DOCUMENTED HIERARCHICAL TAXONOMY")
log("-" * 80)

taxonomy = read_csv(TAXONOMY)

required_columns = {"parent", "child"}

if not required_columns.issubset(taxonomy.columns):

    raise ValueError(
        f"Unexpected taxonomy schema: {list(taxonomy.columns)}"
    )

edges = taxonomy[
    ["parent", "child"]
].copy()

edges["parent"] = edges["parent"].str.strip()
edges["child"] = edges["child"].str.strip()

assert edges["parent"].ne("").all()
assert edges["child"].ne("").all()
assert not edges.duplicated().any()

assert len(edges) == 40

# Each documented sub-characteristic must have
# exactly one parent characteristic.

assert edges["child"].is_unique

PARENTS = sorted(edges["parent"].unique())
CHILDREN = sorted(edges["child"].unique())

assert len(PARENTS) == 9
assert len(CHILDREN) == 40

assert not set(PARENTS) & set(CHILDREN)

CHILD_TO_PARENT = dict(
    zip(edges["child"], edges["parent"])
)

PARENT_TO_CHILDREN = {
    parent: sorted(
        edges.loc[
            edges["parent"].eq(parent),
            "child"
        ].tolist()
    )
    for parent in PARENTS
}

# Confirm consistency with the documented code prefixes.
# The audited edge table remains the mapping authority.

for child, parent in CHILD_TO_PARENT.items():

    assert child.split(".")[0] == parent

log(f"Parent characteristics: {len(PARENTS)}")
log(f"Documented child categories: {len(CHILDREN)}")
log(f"Parent-child edges: {len(edges)}")

for parent, children in PARENT_TO_CHILDREN.items():

    log(
        f"  {parent:5s} | "
        f"{len(children):2d} children | "
        f"{', '.join(children)}"
    )

# ============================================================
# 3. VERIFY RELEASED HIERARCHICAL ANNOTATIONS
# ============================================================

log("\n3. HIERARCHICAL ANNOTATION VERIFICATION")
log("-" * 80)

hierarchy_checks = []

CLASSIFICATION_POPULATIONS = {
    "primary": primary,
    "pilot_inclusive": pilot_inclusive
}

parsed_populations = {}

for name, data in CLASSIFICATION_POPULATIONS.items():

    parent_sets = data["characteristic"].apply(
        split_labels
    )

    child_sets = data["subCharacteristic"].apply(
        split_labels
    )

    parsed_populations[name] = (
        parent_sets,
        child_sets
    )

    issues = []

    for index, row in data.iterrows():

        parents = parent_sets.loc[index]
        children = child_sets.loc[index]

        unknown_parents = parents - set(PARENTS)
        unknown_children = children - set(CHILDREN)

        derived_parents = {
            CHILD_TO_PARENT[child]
            for child in children
            if child in CHILD_TO_PARENT
        }

        valid = (
            bool(parents)
            and bool(children)
            and not unknown_parents
            and not unknown_children
            and derived_parents == parents
        )

        hierarchy_checks.append({
            "population": name,
            "requirementID": row["requirementID"],
            "projectID": row["projectID"],
            "released_parents": "; ".join(sorted(parents)),
            "released_children": "; ".join(sorted(children)),
            "derived_parents": "; ".join(sorted(derived_parents)),
            "unknown_parents": "; ".join(sorted(unknown_parents)),
            "unknown_children": "; ".join(sorted(unknown_children)),
            "hierarchy_valid": valid
        })

        if not valid:
            issues.append(row["requirementID"])

    log(
        f"{name:20s} | "
        f"Records={len(data)} | "
        f"Hierarchy violations={len(issues)}"
    )

    if issues:

        save_csv(
            TABLE_DIR / "03_hierarchy_validation_failures.csv",
            hierarchy_checks
        )

        raise ValueError(
            f"Hierarchy violations detected: {issues}"
        )

log("Hierarchy consistency: PASS")

# ============================================================
# 4. FIXED TAXONOMY AND LABEL INDEXES
# ============================================================

log("\n4. FIXED TAXONOMY AND LABEL INDEXES")
log("-" * 80)

PARENT_INDEX = {
    label: index
    for index, label in enumerate(PARENTS)
}

CHILD_INDEX = {
    label: index
    for index, label in enumerate(CHILDREN)
}

# Use a fixed, documented taxonomy.
# Do not prune classes using held-out test support.

PARENT_COLUMNS = [
    f"parent__{label}"
    for label in PARENTS
]

CHILD_COLUMNS = [
    f"child__{label}"
    for label in CHILDREN
]

# Parent-child incidence matrix:
# rows = parents
# columns = children

incidence = np.zeros(
    (len(PARENTS), len(CHILDREN)),
    dtype=np.int8
)

for child, parent in CHILD_TO_PARENT.items():

    incidence[
        PARENT_INDEX[parent],
        CHILD_INDEX[child]
    ] = 1

assert incidence.sum() == 40

assert np.all(
    incidence.sum(axis=0) == 1
)

assert np.all(
    incidence.sum(axis=1) > 0
)

incidence_df = pd.DataFrame(
    incidence,
    columns=CHILDREN
)

incidence_df.insert(
    0,
    "parent",
    PARENTS
)

save_csv(
    TABLE_DIR / "03_parent_child_incidence_matrix.csv",
    incidence_df
)

log(f"Parent target dimensions: {len(PARENTS)}")
log(f"Child target dimensions: {len(CHILDREN)}")
log(f"Incidence matrix shape: {incidence.shape}")

# ============================================================
# 5. MULTI-HOT TARGET ENCODING
# ============================================================

log("\n5. MULTI-HOT TARGET ENCODING")
log("-" * 80)

encoding_summary = []
label_support = []

encoded_populations = {}


def encode_labels(label_sets, index_map):

    matrix = np.zeros(
        (len(label_sets), len(index_map)),
        dtype=np.int8
    )

    for row_number, labels in enumerate(label_sets):

        for label in labels:

            matrix[
                row_number,
                index_map[label]
            ] = 1

    return matrix


for name, data in CLASSIFICATION_POPULATIONS.items():

    parent_sets, child_sets = parsed_populations[name]

    parent_matrix = encode_labels(
        parent_sets,
        PARENT_INDEX
    )

    child_matrix = encode_labels(
        child_sets,
        CHILD_INDEX
    )

    # Derive parent indicators from child indicators.

    derived_parent_matrix = (
        child_matrix @ incidence.T > 0
    ).astype(np.int8)

    assert np.array_equal(
        parent_matrix,
        derived_parent_matrix
    )

    assert np.all(
        parent_matrix.sum(axis=1) >= 1
    )

    assert np.all(
        child_matrix.sum(axis=1) >= 1
    )

    assert set(
        np.unique(parent_matrix)
    ).issubset({0, 1})

    assert set(
        np.unique(child_matrix)
    ).issubset({0, 1})

    metadata = data[
        ["requirementID", "projectID"]
    ].reset_index(drop=True)

    parent_df = pd.concat(
        [
            metadata,
            pd.DataFrame(
                parent_matrix,
                columns=PARENT_COLUMNS
            )
        ],
        axis=1
    )

    child_df = pd.concat(
        [
            metadata,
            pd.DataFrame(
                child_matrix,
                columns=CHILD_COLUMNS
            )
        ],
        axis=1
    )

    combined_df = pd.concat(
        [
            metadata,
            pd.DataFrame(
                parent_matrix,
                columns=PARENT_COLUMNS
            ),
            pd.DataFrame(
                child_matrix,
                columns=CHILD_COLUMNS
            )
        ],
        axis=1
    )

    save_csv(
        VALIDATED_DIR /
        f"03_{name}_parent_targets.csv",
        parent_df
    )

    save_csv(
        VALIDATED_DIR /
        f"03_{name}_child_targets.csv",
        child_df
    )

    save_csv(
        VALIDATED_DIR /
        f"03_{name}_hierarchical_targets.csv",
        combined_df
    )

    encoded_populations[name] = {
        "parent_matrix": parent_matrix,
        "child_matrix": child_matrix
    }

    for level, matrix, labels in [
        ("parent", parent_matrix, PARENTS),
        ("child", child_matrix, CHILDREN)
    ]:

        cardinality = matrix.sum(axis=1)
        support = matrix.sum(axis=0)

        result = {
            "population": name,
            "level": level,
            "records": len(data),
            "target_dimensions": len(labels),
            "active_labels": int((support > 0).sum()),
            "zero_support_labels": int((support == 0).sum()),
            "total_label_assignments": int(matrix.sum()),
            "single_label_records": int(
                (cardinality == 1).sum()
            ),
            "multilabel_records": int(
                (cardinality > 1).sum()
            ),
            "mean_cardinality": float(cardinality.mean()),
            "label_density": float(matrix.mean()),
            "maximum_cardinality": int(cardinality.max())
        }

        encoding_summary.append(result)

        for label_index, label in enumerate(labels):

            positive = matrix[:, label_index] == 1

            positive_projects = data.loc[
                positive, "projectID"
            ].nunique()

            label_support.append({
                "population": name,
                "level": level,
                "label": label,
                "label_index": label_index,
                "positive_records": int(positive.sum()),
                "negative_records": int((~positive).sum()),
                "positive_projects": positive_projects,
                "zero_support": not positive.any(),
                "support_below_30": int(positive.sum()) < 30
            })

        log(
            f"{name:16s} | "
            f"{level:6s} | "
            f"Shape={matrix.shape} | "
            f"Active={result['active_labels']} | "
            f"Multi={result['multilabel_records']}"
        )

encoding_df = pd.DataFrame(encoding_summary)
support_df = pd.DataFrame(label_support)

primary_support = support_df.loc[
    support_df["population"].eq("primary")
]

zero_support_children = primary_support.loc[
    primary_support["level"].eq("child")
    & primary_support["zero_support"],
    "label"
].tolist()

assert zero_support_children == ["SF.SIN"]

primary_child_matrix = encoded_populations[
    "primary"
]["child_matrix"]

assert int(
    (primary_child_matrix.sum(axis=1) > 1).sum()
) == 185

log("\nPrimary target encoding summary:")

log(
    encoding_df.loc[
        encoding_df["population"].eq("primary")
    ].round(6).to_string(index=False)
)

log(f"\nZero-support child categories: {zero_support_children}")

log("Unsupported categories retained: YES")
log("Rare categories removed: 0")

# ============================================================
# 6. PROVISIONAL DEFECT TARGET ENCODING
# ============================================================

log("\n6. PROVISIONAL DEFECT TARGET ENCODING")
log("-" * 80)

# Defect-positive convention:
# 1 = defect present
# 0 = defect absent
#
# These mappings remain provisional until
# annotation policy approval is completed.

DEFECT_DEFINITIONS = {
    "non_conformance": {
        "source": "isConforming",
        "defect_value": "0",
        "role": "PRIMARY_CANDIDATE"
    },

    "non_singularity": {
        "source": "isAtomic",
        "defect_value": "0",
        "role": "SECONDARY_CONDITIONAL"
    },

    "ambiguity_cue_present": {
        "source": "isAmbiguous",
        "defect_value": "1",
        "role": "EXPLORATORY"
    }
}

DEFECT_POPULATIONS = {
    "primary": primary,
    "alternative_defect": defect_population,
    "pilot_inclusive": pilot_inclusive
}

defect_summary = []

for name, data in DEFECT_POPULATIONS.items():

    targets = data[
        ["requirementID", "projectID"]
    ].copy()

    for target_name, definition in DEFECT_DEFINITIONS.items():

        source = definition["source"]
        raw = data[source]

        assert raw.isin(["0", "1"]).all()

        encoded = raw.eq(
            definition["defect_value"]
        ).astype(np.int8)

        targets[target_name] = encoded

        # Verify reversible encoding.

        reconstructed = np.where(
            encoded.eq(1),
            definition["defect_value"],
            "1" if definition["defect_value"] == "0" else "0"
        )

        assert np.array_equal(
            reconstructed,
            raw.to_numpy()
        )

        result = {
            "population": name,
            "target": target_name,
            "source_variable": source,
            "defect_value": definition["defect_value"],
            "records": len(data),
            "positive_records": int(encoded.sum()),
            "negative_records": int(encoded.eq(0).sum()),
            "positive_projects": data.loc[
                encoded.eq(1), "projectID"
            ].nunique(),
            "negative_projects": data.loc[
                encoded.eq(0), "projectID"
            ].nunique(),
            "positive_pct": float(100 * encoded.mean()),
            "research_role": definition["role"],
            "encoding_status": "PROVISIONAL"
        }

        defect_summary.append(result)

    save_csv(
        VALIDATED_DIR /
        f"03_{name}_provisional_defect_targets.csv",
        targets
    )

defect_df = pd.DataFrame(defect_summary)

primary_defects = defect_df.loc[
    defect_df["population"].eq("primary")
]

expected_counts = {
    "non_conformance": 1138,
    "non_singularity": 687,
    "ambiguity_cue_present": 1171
}

for target, expected in expected_counts.items():

    observed = primary_defects.loc[
        primary_defects["target"].eq(target),
        "positive_records"
    ].iloc[0]

    assert observed == expected

log(
    defect_df[
        [
            "population",
            "target",
            "positive_records",
            "negative_records",
            "positive_pct"
        ]
    ].round(4).to_string(index=False)
)

log("Defect encoding reconstruction: PASS")
log("Final defect semantic approval: PENDING")

# ============================================================
# 7. EXPLICIT HIERARCHICAL TARGET RECONSTRUCTION
# ============================================================

log("\n7. TARGET ROUND-TRIP VALIDATION")
log("-" * 80)

reconstruction_results = []

for name, data in CLASSIFICATION_POPULATIONS.items():

    path = (
        VALIDATED_DIR /
        f"03_{name}_hierarchical_targets.csv"
    )

    exported = read_csv(path)

    assert exported["requirementID"].eq(
        data["requirementID"].reset_index(drop=True)
    ).all()

    assert exported["projectID"].eq(
        data["projectID"].reset_index(drop=True)
    ).all()

    for column in PARENT_COLUMNS + CHILD_COLUMNS:

        assert exported[column].isin(["0", "1"]).all()

    parent_matrix = exported[
        PARENT_COLUMNS
    ].to_numpy(dtype=np.int8)

    child_matrix = exported[
        CHILD_COLUMNS
    ].to_numpy(dtype=np.int8)

    raw_parent_sets, raw_child_sets = parsed_populations[name]

    reconstructed_parents = [
        frozenset(
            label
            for label, value in zip(PARENTS, row)
            if value == 1
        )
        for row in parent_matrix
    ]

    reconstructed_children = [
        frozenset(
            label
            for label, value in zip(CHILDREN, row)
            if value == 1
        )
        for row in child_matrix
    ]

    assert reconstructed_parents == raw_parent_sets.tolist()
    assert reconstructed_children == raw_child_sets.tolist()

    reconstructed_parent_matrix = (
        child_matrix @ incidence.T > 0
    ).astype(np.int8)

    assert np.array_equal(
        reconstructed_parent_matrix,
        parent_matrix
    )

    reconstruction_results.append({
        "population": name,
        "records": len(data),
        "parent_target_reconstruction": "PASS",
        "child_target_reconstruction": "PASS",
        "hierarchical_consistency": "PASS",
        "identifier_alignment": "PASS"
    })

    log(f"{name:20s} | Reconstruction: PASS")

assert sha256(SOURCE) == source_hash

log("Original source unchanged: PASS")

# ============================================================
# 8. LABEL INDEX REGISTER
# ============================================================

log("\n8. LABEL INDEX REGISTER")
log("-" * 80)

label_register = []

for parent in PARENTS:

    label_register.append({
        "level": "parent",
        "label": parent,
        "index": PARENT_INDEX[parent],
        "parent": "",
        "target_column": f"parent__{parent}",
        "documented_taxonomy_member": True
    })

for child in CHILDREN:

    label_register.append({
        "level": "child",
        "label": child,
        "index": CHILD_INDEX[child],
        "parent": CHILD_TO_PARENT[child],
        "target_column": f"child__{child}",
        "documented_taxonomy_member": True
    })

log(f"Registered classification labels: {len(label_register)}")

# ============================================================
# 9. TRAINING AND EVALUATION POLICY
# ============================================================

log("\n9. TARGET AVAILABILITY POLICY")
log("-" * 80)

target_policy = [
    {
        "component": "Documented taxonomy",
        "policy": "Fixed 9-parent and 40-child vocabulary",
        "status": "VERIFIED"
    },
    {
        "component": "Classification supervision",
        "policy": "Multi-hot parent and child targets",
        "status": "CANDIDATE"
    },
    {
        "component": "Zero-support labels",
        "policy": "Retain taxonomy; report unsupported labels",
        "status": "REQUIRED"
    },
    {
        "component": "Training-absent labels",
        "policy": (
            "Identify using training partitions only; "
            "retain corresponding test annotations"
        ),
        "status": "REQUIRED"
    },
    {
        "component": "Class weighting",
        "policy": (
            "Estimate using training data only; "
            "handle zero-positive classes explicitly"
        ),
        "status": "REQUIRED"
    },
    {
        "component": "Parent predictions",
        "policy": (
            "Gold parents must not be supplied "
            "to operational child classifiers"
        ),
        "status": "REQUIRED"
    },
    {
        "component": "Hierarchical prediction consistency",
        "policy": (
            "Evaluate independent predictions and "
            "candidate hierarchy-consistent inference"
        ),
        "status": "PENDING_PROTOCOL"
    },
    {
        "component": "Gold defect annotations",
        "policy": "Supervision, diagnosis and oracle analysis only",
        "status": "REQUIRED"
    },
    {
        "component": "Alternative defect population",
        "policy": (
            "Respect outer test, tuning and "
            "calibration group boundaries"
        ),
        "status": "REQUIRED"
    },
    {
        "component": "Target information leakage",
        "policy": (
            "Load features through an explicit input allowlist; "
            "never use complete annotation tables as features"
        ),
        "status": "REQUIRED"
    }
]

for item in target_policy:

    log(f"{item['component']}: {item['policy']}")

# ============================================================
# 10. GENERATE FIGURES
# ============================================================

log("\n10. GENERATE FIGURES")
log("-" * 80)

# Figure 1: Parent-child taxonomy incidence

fig, ax = plt.subplots(figsize=(15, 6))

image = ax.imshow(
    incidence,
    aspect="auto",
    interpolation="nearest",
    cmap="Blues",
    vmin=0,
    vmax=1
)

ax.set_xticks(range(len(CHILDREN)))

ax.set_xticklabels(
    CHILDREN,
    rotation=90,
    fontsize=8
)

ax.set_yticks(range(len(PARENTS)))
ax.set_yticklabels(PARENTS)

ax.set_xlabel("Sub-characteristics")
ax.set_ylabel("Characteristics")

ax.set_title(
    "03 | Documented parent-child taxonomy"
)

save_figure(
    fig,
    "03_hierarchical_taxonomy_incidence.png"
)

# Figure 2: Primary parent support

plot = primary_support.loc[
    primary_support["level"].eq("parent")
].sort_values("positive_records")

fig, ax = plt.subplots(figsize=(9, 6))

bars = ax.barh(
    plot["label"],
    plot["positive_records"]
)

ax.bar_label(bars, padding=3)

ax.set_xlim(
    0,
    plot["positive_records"].max() * 1.15
)

ax.set_xlabel("Positive requirements")
ax.set_title("03 | Primary parent target support")

save_figure(
    fig,
    "03_primary_parent_target_support.png"
)

# Figure 3: Primary child support

plot = primary_support.loc[
    primary_support["level"].eq("child")
].sort_values("positive_records")

fig, ax = plt.subplots(figsize=(10, 13))

bars = ax.barh(
    plot["label"],
    plot["positive_records"]
)

ax.bar_label(
    bars,
    fontsize=7,
    padding=3
)

ax.set_xlim(
    0,
    plot["positive_records"].max() * 1.15
)

ax.axvline(
    30,
    linestyle="--",
    label="Descriptive support threshold"
)

ax.set_xlabel("Positive requirements")
ax.set_title("03 | Primary child target support")
ax.legend()

save_figure(
    fig,
    "03_primary_child_target_support.png"
)

# Figure 4: Provisional binary defect support

fig, ax = plt.subplots(figsize=(10, 6))

positions = np.arange(len(primary_defects))
width = 0.35

positive_bars = ax.bar(
    positions - width / 2,
    primary_defects["positive_records"],
    width,
    label="Defect present"
)

negative_bars = ax.bar(
    positions + width / 2,
    primary_defects["negative_records"],
    width,
    label="Defect absent"
)

ax.bar_label(positive_bars, padding=3)
ax.bar_label(negative_bars, padding=3)

ax.set_xticks(positions)

ax.set_xticklabels(
    primary_defects["target"],
    rotation=15,
    ha="right"
)

ax.set_ylim(
    0,
    max(
        primary_defects["positive_records"].max(),
        primary_defects["negative_records"].max()
    ) * 1.15
)

ax.set_ylabel("Requirements")
ax.set_title("03 | Provisional defect target distribution")
ax.legend()

save_figure(
    fig,
    "03_primary_provisional_defect_support.png"
)

# ============================================================
# 11. SAVE ANALYTICAL TABLES
# ============================================================

tables = {
    "03_hierarchy_validation.csv":
        hierarchy_checks,

    "03_label_index_register.csv":
        label_register,

    "03_target_encoding_summary.csv":
        encoding_df,

    "03_target_label_support.csv":
        support_df,

    "03_provisional_defect_target_summary.csv":
        defect_df,

    "03_target_reconstruction_validation.csv":
        reconstruction_results,

    "03_target_availability_policy.csv":
        target_policy
}

for filename, data in tables.items():

    save_csv(
        TABLE_DIR / filename,
        data
    )

# ============================================================
# 12. SAVE MACHINE-READABLE TAXONOMY
# ============================================================

taxonomy_manifest = {
    "research_name": "DSHC",
    "phase": 3,
    "script": "03",

    "taxonomy_type": (
        "Two-level product-quality hierarchy"
    ),

    "parent_count": len(PARENTS),
    "child_count": len(CHILDREN),

    "parent_labels": PARENTS,
    "child_labels": CHILDREN,

    "parent_index": PARENT_INDEX,
    "child_index": CHILD_INDEX,

    "child_to_parent": CHILD_TO_PARENT,
    "parent_to_children": PARENT_TO_CHILDREN,

    "parent_target_columns": PARENT_COLUMNS,
    "child_target_columns": CHILD_COLUMNS,

    "incidence_matrix": incidence.tolist(),

    "zero_support_primary_children": (
        zero_support_children
    ),

    "zero_support_labels_removed": False,

    "taxonomy_source": str(
        TAXONOMY.relative_to(ROOT)
    ),

    "taxonomy_source_sha256": sha256(TAXONOMY),

    "source_dataset_sha256": source_hash,

    "hierarchy_validated": True
}

taxonomy_path = (
    VALIDATED_DIR /
    "03_hierarchical_taxonomy.json"
)

save_json(
    taxonomy_path,
    taxonomy_manifest
)

# ============================================================
# 13. SAVE TARGET ENCODING MANIFEST
# ============================================================

encoding_manifest = {
    "research_name": "DSHC",
    "phase": 3,
    "script": "03",

    "created_at": datetime.now().isoformat(),

    "source_dataset_sha256": source_hash,

    "primary_records": len(primary),

    "primary_projects": int(
        primary["projectID"].nunique()
    ),

    "classification_target_type": "MULTI_HOT",

    "parent_dimensions": len(PARENTS),
    "child_dimensions": len(CHILDREN),

    "total_classification_dimensions": (
        len(PARENTS) + len(CHILDREN)
    ),

    "active_primary_child_labels": int(
        (primary_child_matrix.sum(axis=0) > 0).sum()
    ),

    "zero_support_primary_children": (
        zero_support_children
    ),

    "defect_target_definitions": DEFECT_DEFINITIONS,

    "classification_encoding_validated": True,

    "defect_encoding_reversible": True,

    "binary_polarities_approved": annotation[
        "all_binary_polarities_approved"
    ],

    "annotation_version_policy_finalized": annotation[
        "annotation_version_policy_finalized"
    ],

    "target_encoding_candidates_constructed": True,

    "target_encoding_finalized": False,

    "research_population_finalized": False,

    "duplicates_removed": 0,
    "labels_modified": 0,
    "rare_labels_removed": 0,

    "gold_annotations_operational_inputs": False,

    "partition_specific_support_verified": False,
    "partitions_finalized": False,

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
    "03_hierarchical_target_encoding_manifest.json"
)

save_json(
    manifest_path,
    encoding_manifest
)

# ============================================================
# 14. FINAL SUMMARY
# ============================================================

log("\n" + "=" * 80)
log("03 | FINAL HIERARCHICAL TARGET ENCODING SUMMARY")
log("=" * 80)

log(f"Primary records              : {len(primary)}")

log(
    "Primary projects             : "
    f"{primary['projectID'].nunique()}"
)

log(f"Parent target dimensions     : {len(PARENTS)}")
log(f"Child target dimensions      : {len(CHILDREN)}")

log(
    "Combined target dimensions   : "
    f"{len(PARENTS) + len(CHILDREN)}"
)

log(
    "Observed child categories    : "
    f"{(primary_child_matrix.sum(axis=0) > 0).sum()}"
)

log(
    "Zero-support children        : "
    f"{zero_support_children}"
)

log(
    "Multilabel child requirements : "
    f"{(primary_child_matrix.sum(axis=1) > 1).sum()}"
)

log("\nENCODING SUMMARY")

log(
    encoding_df.round(6).to_string(index=False)
)

log("\nDEFECT TARGET SUMMARY")

log(
    primary_defects[
        [
            "target",
            "positive_records",
            "negative_records",
            "research_role"
        ]
    ].to_string(index=False)
)

log("\nRESEARCH STATUS")

log("Documented taxonomy verification : PASS")
log("Parent-child consistency         : PASS")
log("Classification reconstruction     : PASS")
log("Defect reconstruction             : PASS")
log("Provisional target construction   : COMPLETED")
log("Binary polarity approval          : PENDING")
log("Final target encoding approval    : PENDING")
log("Partition-specific label support  : PENDING")
log("Duplicate handling                : PENDING")
log("Dataset freeze                    : PENDING")
log("Modeling approval                 : PENDING")
log("Model training                    : NO")
log("Source records removed            : 0")
log("Raw labels modified               : 0")
log("Rare labels removed               : 0")

report_path = (
    REPORT_DIR /
    "03_hierarchical_taxonomy_target_encoding_report.txt"
)

log("\nSAVED OUTPUTS")
log("-" * 80)

for path in SAVED + [report_path]:

    log(str(path.relative_to(ROOT)))

log("\n" + "=" * 80)
log("03 | HIERARCHICAL TARGET ENCODING COMPLETED")
log("=" * 80)

report_path.write_text(
    "\n".join(REPORT) + "\n",
    encoding="utf-8"
)
