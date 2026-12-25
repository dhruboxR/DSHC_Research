import ast
import hashlib
import importlib.util
import json
import sys

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path.cwd().resolve()

EXP = ROOT / "experiments"

EXT = EXP / "research_extension"

ROB = EXP / "robustness"

IND = EXP / "independent_evaluation"

BASE = EXP / "baselines"

V = EXT / "outputs/validated"

T = EXT / "outputs/tables"

P = EXT / "outputs/features/contextual/action_supervision"

FREEZE = (
    ROOT / "dataset/preparation/outputs/frozen/DSHC_v1"
)

MANIFEST = (
    V / "08B_contextual_hierarchical_loss_manifest.json"
)

LOCK = (
    V / "08B_contextual_action_supervision_lock.json"
)

CONFIGURATIONS = [
    "X06_U05",
    "X06_B05",
    "X06_UT",
    "X06_BT"
]

FOLDS = [1, 2, 3]

EXPECTED_RECORDS = {
    1: 860,
    2: 934,
    3: 779
}

BACKOFF_COST = 0.5

MINIMUM_RECORDS = 50

MINIMUM_COMPONENTS = 10

META = [
    "requirementID",
    "projectID",
    "leakage_group",
    "outer_fold",
    "crossfit_fold",
    "configuration"
]

DTYPE = {
    "requirementID": str,
    "projectID": str,
    "leakage_group": str
}

CHECKS = []

SOURCES = {}

SAVED = []

INVENTORIES = []


# ============================================================
# UTILITIES
# ============================================================

def check(name, condition):

    passed = bool(condition)

    CHECKS.append({
        "check": name,
        "passed": passed
    })

    if not passed:
        raise RuntimeError(name)


def resolve(path):

    path = Path(path)

    if not path.is_absolute():
        path = ROOT / path

    return path.resolve()


def relative(path):

    return str(
        resolve(path).relative_to(ROOT)
    )


def sha256(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as handle:

        for block in iter(
            lambda: handle.read(1024 * 1024),
            b""
        ):
            digest.update(block)

    return digest.hexdigest()


def read_json(path):

    return json.loads(
        Path(path).read_text()
    )


def register(path, expected):

    path = resolve(path)

    check(
        f"Source exists: {relative(path)}",
        path.is_file()
    )

    actual = sha256(path)

    check(
        f"Source checksum verified: {relative(path)}",
        actual == expected
    )

    SOURCES[relative(path)] = actual

    return path


def inventory_from(document):

    inventory = {}

    def add(path, digest):

        path = resolve(path)

        if path in inventory:

            check(
                f"Consistent inventory: {relative(path)}",
                inventory[path] == digest
            )

        inventory[path] = digest

    def walk(value):

        if isinstance(value, dict):

            if (
                isinstance(value.get("path"), str)
                and isinstance(
                    value.get("sha256"), str
                )
            ):

                add(
                    value["path"],
                    value["sha256"]
                )

            for key, item in value.items():

                if (
                    isinstance(item, str)
                    and len(item) == 64
                    and key.startswith(
                        ("experiments/", "dataset/")
                    )
                    and all(
                        c in "0123456789abcdef"
                        for c in item.lower()
                    )
                ):

                    add(key, item)

                elif isinstance(
                    item, (dict, list)
                ):

                    walk(item)

        elif isinstance(value, list):

            for item in value:
                walk(item)

    walk(document)

    return inventory


def load_manifest(path, expected):

    path = register(path, expected)

    document = read_json(path)

    inventory = inventory_from(document)

    check(
        f"Manifest inventory recovered: {path.name}",
        len(inventory) > 0
    )

    INVENTORIES.append(inventory)

    return document


def verified_source(path):

    path = resolve(path)

    expected = {
        inventory[path]
        for inventory in INVENTORIES
        if path in inventory
    }

    check(
        f"Unique registered checksum: {relative(path)}",
        len(expected) == 1
    )

    return register(
        path,
        next(iter(expected))
    )


def frozen_file(name):

    matches = list(
        FREEZE.rglob(name)
    )

    check(
        f"Unique frozen file: {name}",
        len(matches) == 1
    )

    return verified_source(matches[0])


def save_json(path, data):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with path.open("x") as handle:

        json.dump(
            data,
            handle,
            indent=2,
            allow_nan=False
        )

        handle.write("\n")

    SAVED.append(path)


def save_csv(path, frame):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    frame.to_csv(
        path,
        index=False,
        mode="x"
    )

    SAVED.append(path)


def artifact(path):

    return {
        "path": relative(path),
        "sha256": sha256(path)
    }


def boolean(values):

    values = np.asarray(values)

    if values.dtype == bool:
        return values

    strings = np.char.lower(
        values.astype(str)
    )

    check(
        "Valid binary feature encoding",
        np.isin(
            strings,
            [
                "true", "false",
                "0", "1",
                "0.0", "1.0"
            ]
        ).all()
    )

    return np.isin(
        strings,
        ["true", "1", "1.0"]
    )


# ============================================================
# INITIAL VALIDATION
# ============================================================

print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 11 | EXTENDED DSHC RESEARCH")
print("08B | CONTEXTUAL HIERARCHICAL LOSS RECONSTRUCTION")
print("=" * 72)

destinations = [
    MANIFEST,
    LOCK,

    T / "08B_contextual_action_support.csv",

    T / "08B_contextual_hierarchical_loss_profiles.csv",

    V / "08B_hierarchical_loss_validation_checks.csv"
]

destinations.extend([

    P / f"08B_action_supervision_outer_{fold:02d}.csv"

    for fold in FOLDS
])

for path in destinations:

    check(
        f"Output does not already exist: {path.name}",
        not path.exists()
    )


# ============================================================
# INHERITED ARTIFACT VERIFICATION
# ============================================================

load_manifest(

    IND / "outputs/validated/"
    "phase10_06_scientific_closure_manifest.json",

    "2968afebc1fc318c4548d101d42b08ccb"
    "3bdffc7a6bae5338d262a3a16699e12"
)

load_manifest(

    ROB / "outputs/validated/"
    "04_robustness_candidate_coverage_manifest.json",

    "b41610ede01a10fa5534ca7e204ba9797"
    "5425446c18131aa9e0d01b0a7687d49"
)

load_manifest(

    ROB / "outputs/validated/"
    "05_robustness_hierarchical_loss_manifest.json",

    "62117f831fcca99418a2982bbafa44e2"
    "346633dd46247a5ab9f211b60c2f20e6"
)

load_manifest(

    V / "08A_traditional_action_risk_manifest.json",

    "81a7431472e6c3bd6ec8c63491158f69"
    "db7a567498d6e53294a36390650c5bd1"
)

load_manifest(

    V / "07B_contextual_development_crossfitting_manifest.json",

    "cf5875f01e36163e9498de48a3101fe9"
    "f30146f219e6909e080c0a2fd0b9d3b9"
)

oof_lock = load_manifest(

    V / "07B_contextual_oof_prediction_lock.json",

    "352b8372029feea201f778c4cf78327a"
    "8c37571e7f6b35102ec6d192a31fd26a"
)

load_manifest(

    V / "07C_contextual_operational_features_manifest.json",

    "c3acfca1a929a27d36448ce139e2ac135"
    "b1a65a59e40d1e0b8f577f7b86c2e80"
)

load_manifest(

    V / "07C_contextual_feature_matrix_lock.json",

    "53c4dd41f0e1807562bfb7fdc26a824"
    "74de0efe17149ed87f0ec92f6ff06dd79"
)

check(
    "Crossfit holdout excluded from own training",

    oof_lock[
        "crossfit_holdout_used_for_own_training"
    ] is False
)

print("Inherited research integrity: PASS")
print("Contextual crossfit prediction lock: PASS")


# ============================================================
# FROZEN HIERARCHICAL TAXONOMY
# ============================================================

taxonomy = read_json(
    frozen_file(
        "03_hierarchical_taxonomy.json"
    )
)

PARENTS = taxonomy["parent_labels"]

CHILDREN = taxonomy["child_labels"]

PARENT_TARGETS = taxonomy[
    "parent_target_columns"
]

CHILD_TARGETS = taxonomy[
    "child_target_columns"
]

TARGETS = PARENT_TARGETS + CHILD_TARGETS

parent_universe = set(PARENTS)

child_universe = set(CHILDREN)

check(
    "Original hierarchical dimensions",

    len(PARENTS) == len(PARENT_TARGETS) == 9

    and len(CHILDREN) == len(CHILD_TARGETS) == 40

    and len(set(TARGETS)) == 49
)

mapping_candidates = []


def recover_mapping(value):

    if isinstance(value, dict):

        if child_universe <= set(value):

            mapping = {
                child: value[child]
                for child in CHILDREN
            }

            if all(
                isinstance(parent, str)
                and parent in parent_universe
                for parent in mapping.values()
            ):

                mapping_candidates.append(
                    mapping
                )

        if parent_universe <= set(value):

            mapping = {}

            valid = True

            for parent in PARENTS:

                children = value[parent]

                if not isinstance(
                    children, list
                ):

                    valid = False
                    break

                for child in children:

                    if (
                        not isinstance(child, str)
                        or child not in child_universe
                        or child in mapping
                    ):

                        valid = False
                        break

                    mapping[child] = parent

                if not valid:
                    break

            if (
                valid
                and set(mapping) == child_universe
            ):

                mapping_candidates.append(
                    mapping
                )

        for nested in value.values():

            recover_mapping(nested)

    elif isinstance(value, list):

        if value and all(
            isinstance(item, dict)
            for item in value
        ):

            for child_key, parent_key in [

                ("child", "parent"),

                ("child_label", "parent_label")
            ]:

                mapping = {}

                valid = True

                for edge in value:

                    child = edge.get(
                        child_key
                    )

                    parent = edge.get(
                        parent_key
                    )

                    if (
                        isinstance(child, str)
                        and isinstance(parent, str)
                        and child in child_universe
                        and parent in parent_universe
                    ):

                        if (
                            child in mapping
                            and mapping[child] != parent
                        ):

                            valid = False

                        mapping[child] = parent

                if (
                    valid
                    and set(mapping) == child_universe
                ):

                    mapping_candidates.append(
                        mapping
                    )

        for nested in value:

            recover_mapping(nested)


recover_mapping(taxonomy)

unique_mappings = {

    json.dumps(mapping, sort_keys=True)

    for mapping in mapping_candidates
}

check(
    "Unique original child-to-parent mapping",
    len(unique_mappings) == 1
)

child_to_parent = json.loads(
    next(iter(unique_mappings))
)

check(
    "All child categories mapped",
    set(child_to_parent) == child_universe
)

print("Hierarchical taxonomy: VERIFIED")
print("Parent categories:", len(PARENTS))
print("Child categories:", len(CHILDREN))


# ============================================================
# FROZEN HIERARCHICAL LOSS IMPLEMENTATION
# ============================================================

loss_policy_path = frozen_file(
    "08_hierarchical_loss_policy.json"
)

loss_policy = read_json(
    loss_policy_path
)

# Recover the original loss module from the frozen release.
# Do not substitute an independently designed loss function.

loss_sources = []

for path in sorted(FREEZE.rglob("*.py")):

    path = path.resolve()

    registered = any(
        path in inventory
        for inventory in INVENTORIES
    )

    if not registered:
        continue

    source = path.read_text()

    tree = ast.parse(source)

    functions = [

        node.name

        for node in tree.body

        if isinstance(
            node, ast.FunctionDef
        )
    ]

    if "hierarchical_decision_loss" in functions:

        loss_sources.append(path)

check(
    "Unique frozen hierarchical loss module",
    len(loss_sources) == 1
)

loss_path = verified_source(
    loss_sources[0]
)

spec = importlib.util.spec_from_file_location(

    "dshc_extension_frozen_hierarchical_loss",

    loss_path
)

loss_module = importlib.util.module_from_spec(
    spec
)

spec.loader.exec_module(
    loss_module
)

frozen_hierarchical_loss = (
    loss_module.hierarchical_decision_loss
)

print(
    "Frozen loss implementation:",
    loss_path.name
)

print("Back-off cost:", BACKOFF_COST)


def hierarchical_loss(
    gold_children,
    predicted_labels
):

    result = frozen_hierarchical_loss(

        gold_children,

        predicted_labels,

        child_to_parent,

        backoff_cost=BACKOFF_COST
    )

    check(
        "Valid frozen loss result",

        isinstance(result, dict)

        and "loss" in result
    )

    loss = float(
        result["loss"]
    )

    check(
        "Hierarchical loss within range",

        np.isfinite(loss)

        and 0 <= loss <= 1
    )

    return loss


# ============================================================
# ORIGINAL CANDIDATE CONSTRUCTION
# ============================================================

def build_candidates(
    predicted_parents,
    predicted_children
):

    parents = set(
        predicted_parents
    )

    children = set(
        predicted_children
    )

    check(
        "Predicted taxonomy labels valid",

        parents <= parent_universe

        and children <= child_universe
    )

    ancestors = {

        child_to_parent[child]

        for child in children
    }

    fine = (
        children
        | (parents - ancestors)
    )

    parent = (
        parents | ancestors
    )

    return {

        "fine": fine,

        "parent": parent,

        "fine_eligible": bool(children),

        "parent_eligible": bool(parent)
    }


# ============================================================
# CONTROLLED LOSS VALIDATION
# ============================================================

example_child = CHILDREN[0]

example_parent = child_to_parent[
    example_child
]

check(
    "Exact child prediction has zero loss",

    np.isclose(

        hierarchical_loss(

            {example_child},

            {example_child}
        ),

        0.0
    )
)

check(
    "Correct parent back-off has registered cost",

    np.isclose(

        hierarchical_loss(

            {example_child},

            {example_parent}
        ),

        BACKOFF_COST
    )
)

example = build_candidates(
    [],
    [example_child]
)

check(
    "Child candidate preserves its ancestor",

    example["fine"] == {example_child}

    and example["parent"] == {example_parent}

    and example["fine_eligible"]

    and example["parent_eligible"]
)

example = build_candidates(
    [example_parent],
    []
)

check(
    "Parent-only prediction disallows fine action",

    not example["fine_eligible"]

    and example["parent_eligible"]
)

example = build_candidates(
    [],
    []
)

check(
    "Empty predictions require review",

    not example["fine_eligible"]

    and not example["parent_eligible"]
)

print("Controlled hierarchical loss checks: PASS")


# ============================================================
# DEVELOPMENT-ONLY DATA LOADER
# ============================================================

loader_path = verified_source(

    BASE / "scripts/dshc_dataset_loader.py"
)

sys.path.insert(
    0,
    str(loader_path.parent)
)

from dshc_dataset_loader import FrozenDatasetLoader

loader = FrozenDatasetLoader()

# Inherited development exact-set outcomes.
# Used only for alignment and outcome reproduction.

outcome_path = verified_source(

    V / "07C_contextual_development_error_outcomes.csv"
)

outcomes = pd.read_csv(

    outcome_path,

    usecols=[
        *META,
        "child_exact_set_error"
    ],

    dtype=DTYPE
)

check(
    "Complete inherited development outcome population",

    len(outcomes) == 10292

    and not outcomes.duplicated(META).any()
)

outcomes["child_exact_set_error"] = boolean(

    outcomes[
        "child_exact_set_error"
    ]
)

print("Development supervision provenance: PASS")


# ============================================================
# RECONSTRUCT CROSS-FITTED ACTION LOSSES
# ============================================================

outputs = {}

print("\nStarting development loss reconstruction")

for fold in FOLDS:

    prediction_path = verified_source(

        EXT / "outputs/predictions/contextual/development_oof"
        / f"07B_contextual_oof_predictions_outer_{fold:02d}.csv"
    )

    predictions = pd.read_csv(

        prediction_path,

        dtype=DTYPE
    )

    n = EXPECTED_RECORDS[fold]

    check(
        "Complete development prediction population",

        len(predictions) == 4 * n
    )

    check(
        "Development-only prediction role",

        predictions["role"].eq(
            "development_oof"
        ).all()

        and predictions["partition_role"].eq(
            "crossfit_holdout"
        ).all()
    )

    check(
        "Development fold identity",

        predictions["outer_fold"].eq(fold).all()

        and set(
            predictions["crossfit_fold"]
        ) == set(FOLDS)
    )

    check(
        "Contextual configuration identity",

        set(predictions["configuration"])

        == set(CONFIGURATIONS)
    )

    check(
        "No gold prediction inputs",

        not any(
            name.startswith("gold_")

            for name in predictions.columns
        )
    )

    check(
        "Unique prediction identities",

        not predictions.duplicated(
            META
        ).any()
    )

    fold_rows = []

    crossfit_ids = set()

    crossfit_groups = set()

    # Load each development holdout only once.

    for crossfit in FOLDS:

        batch = loader.load(

            outer_fold=fold,

            stage="crossfit",

            role="crossfit_holdout",

            population="primary",

            task="classification",

            crossfit_fold=crossfit
        )

        check(
            "Authorized development supervision role",

            batch.role == "crossfit_holdout"
        )

        metadata = batch.metadata[
            [
                "requirementID",
                "projectID",
                "leakage_group"
            ]
        ].copy().reset_index(drop=True)

        for column in [
            "requirementID",
            "projectID",
            "leakage_group"
        ]:

            metadata[column] = (
                metadata[column].astype(str)
            )

        check(
            "Unique development metadata",

            metadata["requirementID"].is_unique
        )

        ids = set(
            metadata["requirementID"]
        )

        groups = set(
            metadata["leakage_group"]
        )

        check(
            "Development crossfit populations disjoint",

            not crossfit_ids.intersection(ids)
        )

        check(
            "Development leakage components disjoint",

            not crossfit_groups.intersection(groups)
        )

        crossfit_ids.update(ids)

        crossfit_groups.update(groups)

        gold = batch.targets[
            TARGETS
        ].to_numpy(dtype=int)

        check(
            "Valid development supervision matrix",

            gold.shape
            == (len(metadata), 49)

            and np.isin(
                gold, [0, 1]
            ).all()
        )

        child_gold = gold[:, 9:].astype(bool)

        for configuration in CONFIGURATIONS:

            subset = predictions.loc[

                predictions["configuration"].eq(
                    configuration
                )

                & predictions["crossfit_fold"].eq(
                    crossfit
                )

            ].copy()

            check(
                "Crossfit requirement alignment",

                subset["requirementID"].is_unique

                and set(
                    subset["requirementID"]
                ) == ids
            )

            subset = (

                subset.set_index(
                    "requirementID"
                )

                .loc[
                    metadata["requirementID"]
                ]

                .reset_index()
            )

            for column in [
                "projectID",
                "leakage_group"
            ]:

                check(
                    f"Aligned development {column}",

                    np.array_equal(

                        subset[column].astype(str),

                        metadata[column]
                    )
                )

            thresholds = subset[
                "classification_threshold"
            ].unique()

            check(
                "Single crossfit threshold",

                len(thresholds) == 1

                and 0 < float(thresholds[0]) < 1
            )

            threshold = float(
                thresholds[0]
            )

            probabilities = subset[

                [
                    f"prob__{target}"
                    for target in TARGETS
                ]

            ].to_numpy(dtype=float)

            predicted = boolean(

                subset[

                    [
                        f"pred__{target}"
                        for target in TARGETS
                    ]

                ].to_numpy()
            )

            trainable = boolean(

                subset[

                    [
                        f"trainable__{target}"
                        for target in TARGETS
                    ]

                ].to_numpy()
            )

            check(
                "Prediction probability range",

                np.isfinite(
                    probabilities
                ).all()

                and (
                    (probabilities >= 0)

                    & (probabilities <= 1)
                ).all()
            )

            check(
                "Crossfit threshold predictions reproduced",

                np.array_equal(

                    predicted,

                    (probabilities >= threshold)
                    & trainable
                )
            )

            for i, row in enumerate(

                subset.itertuples(
                    index=False
                )
            ):

                gold_children = {

                    label

                    for label, present in zip(
                        CHILDREN,
                        child_gold[i]
                    )

                    if present
                }

                predicted_parents = {

                    label

                    for label, present in zip(
                        PARENTS,
                        predicted[i, :9]
                    )

                    if present
                }

                predicted_children = {

                    label

                    for label, present in zip(
                        CHILDREN,
                        predicted[i, 9:]
                    )

                    if present
                }

                candidates = build_candidates(

                    predicted_parents,

                    predicted_children
                )

                fine_eligible = candidates[
                    "fine_eligible"
                ]

                parent_eligible = candidates[
                    "parent_eligible"
                ]

                fine_loss = (

                    hierarchical_loss(

                        gold_children,

                        candidates["fine"]
                    )

                    if fine_eligible

                    else np.nan
                )

                parent_loss = (

                    hierarchical_loss(

                        gold_children,

                        candidates["parent"]
                    )

                    if parent_eligible

                    else np.nan
                )

                fold_rows.append({

                    "requirementID":
                        row.requirementID,

                    "projectID":
                        row.projectID,

                    "leakage_group":
                        row.leakage_group,

                    "outer_fold": fold,

                    "crossfit_fold": crossfit,

                    "configuration":
                        configuration,

                    "role":
                        "development_oof",

                    "analysis_role":
                        "EXPLORATORY",

                    "classification_threshold":
                        threshold,

                    "fine_candidate":

                        json.dumps(

                            sorted(
                                candidates["fine"]
                            )
                        ),

                    "parent_candidate":

                        json.dumps(

                            sorted(
                                candidates["parent"]
                            )
                        ),

                    "fine_eligible":
                        fine_eligible,

                    "parent_eligible":
                        parent_eligible,

                    "automated_eligible":

                        fine_eligible
                        or parent_eligible,

                    "fine_loss":
                        fine_loss,

                    "parent_loss":
                        parent_loss,

                    "child_exact_set_error":

                        gold_children
                        != predicted_children
                })

            print(

                f"Outer {fold} / "
                f"Crossfit {crossfit} / "
                f"{configuration} | "
                f"Records={len(subset)} | PASS"
            )

    check(
        "Complete development partition",

        len(crossfit_ids) == n
    )

    frame = pd.DataFrame(
        fold_rows
    )

    check(
        "Complete fold supervision",

        len(frame) == 4 * n

        and not frame.duplicated(
            META
        ).any()
    )

    outputs[fold] = frame


# ============================================================
# OUTCOME REPRODUCTION
# ============================================================

combined = pd.concat(

    outputs.values(),

    ignore_index=True
)

check(
    "Complete development action supervision",

    len(combined) == 10292
)

comparison = combined.merge(

    outcomes,

    on=META,

    how="outer",

    suffixes=(
        "_reconstructed",
        "_original"
    ),

    indicator=True,

    validate="one_to_one"
)

check(
    "Complete inherited outcome alignment",

    len(comparison) == 10292

    and comparison["_merge"].eq(
        "both"
    ).all()
)

check(
    "Development exact-set errors reproduced",

    np.array_equal(

        comparison[
            "child_exact_set_error_reconstructed"
        ],

        comparison[
            "child_exact_set_error_original"
        ]
    )
)

print("\nDevelopment error outcome reproduction: PASS")


# ============================================================
# LOSS AND TRAINING SUPPORT VALIDATION
# ============================================================

profiles = []

support = []

for configuration in CONFIGURATIONS:

    for fold in FOLDS:

        subset = combined.loc[

            combined["configuration"].eq(
                configuration
            )

            & combined["outer_fold"].eq(fold)
        ]

        for action in [
            "FINE",
            "PARENT"
        ]:

            prefix = action.lower()

            eligible = subset[
                f"{prefix}_eligible"
            ].to_numpy(dtype=bool)

            losses = subset[
                f"{prefix}_loss"
            ].to_numpy(dtype=float)

            check(
                "Ineligible action losses undefined",

                np.isnan(
                    losses[~eligible]
                ).all()
            )

            check(
                "Eligible action losses valid",

                np.isfinite(
                    losses[eligible]
                ).all()

                and (
                    (losses[eligible] >= 0)

                    & (losses[eligible] <= 1)
                ).all()
            )

            eligible_records = int(
                eligible.sum()
            )

            eligible_components = int(

                subset.loc[

                    eligible,

                    "leakage_group"
                ].nunique()
            )

            unique_losses = int(

                len(
                    np.unique(
                        losses[eligible]
                    )
                )
            )

            support_pass = (

                eligible_records >= MINIMUM_RECORDS

                and eligible_components
                >= MINIMUM_COMPONENTS
            )

            ridge_feasible = (

                support_pass

                and unique_losses > 1
            )

            if not support_pass:

                status = (
                    "INFEASIBLE_INSUFFICIENT_SUPPORT"
                )

            elif unique_losses == 1:

                status = (
                    "CONSTANT_SUPERVISION_REVIEW_REQUIRED"
                )

            else:

                status = "READY_FOR_RIDGE"

            mean_loss = (

                float(
                    losses[eligible].mean()
                )

                if eligible_records

                else np.nan
            )

            support.append({

                "configuration":
                    configuration,

                "outer_fold":
                    fold,

                "action":
                    action,

                "eligible_records":
                    eligible_records,

                "eligible_components":
                    eligible_components,

                "unique_loss_values":
                    unique_losses,

                "minimum_records":
                    MINIMUM_RECORDS,

                "minimum_components":
                    MINIMUM_COMPONENTS,

                "support_pass":
                    support_pass,

                "ridge_feasible":
                    ridge_feasible,

                "planned_fit_status":
                    status
            })

            profiles.append({

                "configuration":
                    configuration,

                "outer_fold":
                    fold,

                "action":
                    action,

                "population_records":
                    len(subset),

                "eligible_records":
                    eligible_records,

                "eligibility_rate":

                    eligible_records
                    / len(subset),

                "mean_hierarchical_loss":
                    mean_loss,

                "backoff_cost":
                    BACKOFF_COST,

                "analysis_role":
                    "EXPLORATORY"
            })

support_frame = pd.DataFrame(
    support
)

profile_frame = pd.DataFrame(
    profiles
)

check(
    "Complete contextual action support profiles",

    len(support_frame) == 24
)

ready_profiles = int(

    support_frame[
        "ridge_feasible"
    ].sum()
)

ready_models = 2 * ready_profiles


# ============================================================
# LOCK DEVELOPMENT SUPERVISION
# ============================================================

supervision_artifacts = []

for fold, frame in outputs.items():

    path = (

        P / f"08B_action_supervision_outer_{fold:02d}.csv"
    )

    save_csv(
        path,
        frame
    )

    supervision_artifacts.append(
        artifact(path)
    )

save_json(

    LOCK,

    {
        "research_name": "DSHC",

        "phase": 11,

        "status": "ACTION_SUPERVISION_LOCKED",

        "analysis_role": "EXPLORATORY",

        "training_role": "development_oof",

        "configurations": CONFIGURATIONS,

        "development_slots": 2573,

        "supervision_records": 10292,

        "action_loss_slots": 20584,

        "backoff_cost": BACKOFF_COST,

        "minimum_records": MINIMUM_RECORDS,

        "minimum_components": MINIMUM_COMPONENTS,

        "development_gold_used_as_supervision": True,

        "gold_operational_features": False,

        "heldout_supervision_requested": False,

        "additional_model_training": False,

        "exported_artifacts":
            supervision_artifacts
    }
)

lock_digest = sha256(LOCK)

for item in supervision_artifacts:

    check(
        "Persistent supervision checksum verified",

        sha256(
            resolve(item["path"])
        ) == item["sha256"]
    )

save_csv(

    T / "08B_contextual_action_support.csv",

    support_frame
)

save_csv(

    T / "08B_contextual_hierarchical_loss_profiles.csv",

    profile_frame
)

save_csv(

    V / "08B_hierarchical_loss_validation_checks.csv",

    pd.DataFrame(CHECKS)
)


# ============================================================
# FINAL MANIFEST
# ============================================================

failed = sum(

    not item["passed"]

    for item in CHECKS
)

save_json(

    MANIFEST,

    {
        "research_name": "DSHC",

        "phase": 11,

        "script": "08B",

        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "analysis_role": "EXPLORATORY",

        "configurations": CONFIGURATIONS,

        "development_slots": 2573,

        "supervision_records": 10292,

        "action_loss_slots": 20584,

        "action_support_profiles": 24,

        "ridge_ready_profiles": ready_profiles,

        "planned_action_risk_models": 48,

        "ridge_ready_models": ready_models,

        "backoff_cost": BACKOFF_COST,

        "exact_set_outcomes_reproduced": True,

        "heldout_supervision_requested": False,

        "additional_model_training": False,

        "original_phase10_preserved": True,

        "frozen_artifacts_modified": False,

        "supervision_lock_sha256": lock_digest,

        "validation_checks": len(CHECKS),

        "failed_validation_checks": failed,

        "source_artifacts": SOURCES,

        "exported_artifacts": [

            artifact(path)

            for path in SAVED
        ]
    }
)


# ============================================================
# FINAL TERMINAL SUMMARY
# ============================================================

print("\n" + "=" * 72)

print("08B | FINAL HIERARCHICAL LOSS SUMMARY")

print("=" * 72)

print("Contextual configurations      : 4")
print("Development slots              : 2573")
print("Action supervision records     : 10292")
print("Action loss slots              : 20584")
print("Action support profiles        : 24")
print("Planned action-risk models      : 48")

print(
    f"Ridge-ready action profiles    : "
    f"{ready_profiles}/24"
)

print(
    f"Ridge-ready models             : "
    f"{ready_models}/48"
)

print(
    f"Validation checks              : "
    f"{len(CHECKS)}"
)

print(
    f"Failed validation checks       : "
    f"{failed}"
)

print("\nCONTEXTUAL HIERARCHICAL LOSS PROFILES")

print(

    profile_frame.to_string(

        index=False,

        float_format=lambda value:
            f"{value:.6f}"
    )
)

print("\nCONTEXTUAL ACTION TRAINING SUPPORT")

print(

    support_frame[
        [
            "configuration",
            "outer_fold",
            "action",
            "eligible_records",
            "eligible_components",
            "unique_loss_values",
            "planned_fit_status"
        ]
    ].to_string(index=False)
)

print("\nRESEARCH STATUS")

print("Hierarchical loss reconstruction : COMPLETED")
print("Development supervision          : LOCKED")
print("Inherited exact-set outcomes     : REPRODUCED")
print("Original loss convention         : PRESERVED")
print("Held-out supervision requested   : NO")
print("Additional model training        : NO")
print("Contextual action-risk training   : PENDING")
print("Research role                    : EXPLORATORY")
print("Frozen artifacts modified        : NO")

print("\nSUPERVISION LOCK CHECKSUM")

print(lock_digest)

print("\nMANIFEST CHECKSUM")

print(sha256(MANIFEST))

print("\n" + "=" * 72)

print("08B | CONTEXTUAL HIERARCHICAL LOSS COMPLETED")

print("=" * 72)
