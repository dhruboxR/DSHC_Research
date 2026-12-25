import argparse
import hashlib
import importlib.util
import json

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

IND = EXP / "independent_evaluation"

V = EXT / "outputs/validated"

T = EXT / "outputs/tables"

P = EXT / "outputs/predictions/selective"

FREEZE = (
    ROOT / "dataset/preparation/outputs/frozen/DSHC_v1"
)

MANIFEST = (
    V / "08E_comparative_selective_evaluation_manifest.json"
)

LOCK = (
    V / "08E_selective_decision_lock.json"
)

TRADITIONAL = [
    "B02",
    "R-B01",
    "R-B02",
    "R-B03"
]

CONTEXTUAL = [
    "X06_U05",
    "X06_B05",
    "X06_UT",
    "X06_BT"
]

CONFIGURATIONS = (
    TRADITIONAL + CONTEXTUAL
)

FOLDS = [1, 2, 3]

EXPECTED_RECORDS = {
    1: 562,
    2: 507,
    3: 657
}

POLICIES = {
    "S04": ("AR01_risk", "AR02_risk"),
    "S05": ("AR03_risk", "AR04_risk")
}

COVERAGE = [
    10, 20, 30, 40, 50,
    60, 70, 80, 90, 100
]

COSTS = [
    0.25,
    0.50,
    0.75
]

META = [
    "requirementID",
    "projectID",
    "leakage_group",
    "outer_fold"
]

KEYS = META + [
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

                f"Consistent checksum: {relative(path)}",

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

    inventory = inventory_from(
        document
    )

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

        f"Unique frozen source: {name}",

        len(matches) == 1
    )

    return verified_source(
        matches[0]
    )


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

        "Valid binary encoding",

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


def align(reference, other, columns=META):

    check(

        "Reference requirement IDs unique",

        reference["requirementID"].is_unique
    )

    check(

        "Source requirement IDs unique",

        other["requirementID"].is_unique
    )

    check(

        "Aligned requirement populations identical",

        set(reference["requirementID"])

        == set(other["requirementID"])
    )

    aligned = (

        other.set_index("requirementID")

        .loc[reference["requirementID"]]

        .reset_index()
    )

    for column in columns:

        if column == "requirementID":

            continue

        check(

            f"Aligned metadata: {column}",

            np.array_equal(

                reference[column].astype(str),

                aligned[column].astype(str)
            )
        )

    return aligned


def ratio(numerator, denominator):

    return (

        float(numerator / denominator)

        if denominator > 0

        else np.nan
    )


# ============================================================
# EXPLICIT EXPLORATORY AUTHORIZATION
# ============================================================

parser = argparse.ArgumentParser()

parser.add_argument(

    "--approve-exploratory-evaluation",

    action="store_true"
)

args = parser.parse_args()

if not args.approve_exploratory_evaluation:

    raise PermissionError(

        "Explicit exploratory evaluation approval required."
    )


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 11 | EXTENDED DSHC RESEARCH")
print("08E | COMPARATIVE SELECTIVE HIERARCHICAL EVALUATION")
print("=" * 72)

destinations = [

    MANIFEST,

    LOCK,

    T / "08E_selective_policy_jobs.csv",

    T / "08E_fold_selective_metrics.csv",

    T / "08E_pooled_selective_metrics.csv",

    T / "08E_matched_selective_comparisons.csv",

    T / "08E_fold_loss_sensitivity.csv",

    T / "08E_pooled_loss_sensitivity.csv",

    V / "08E_evaluated_action_candidates.csv",

    V / "08E_selective_evaluation_validation_checks.csv"
]

for fold in FOLDS:

    destinations.append(

        P / f"08E_selective_decisions_outer_{fold:02d}.csv"
    )

for path in destinations:

    check(

        f"Output does not already exist: {relative(path)}",

        not path.exists()
    )


# ============================================================
# INHERITED PROVENANCE
# ============================================================

load_manifest(

    IND / "outputs/validated/"
    "phase10_06_scientific_closure_manifest.json",

    "2968afebc1fc318c4548d101d42b08ccb"
    "3bdffc7a6bae5338d262a3a16699e12"
)

load_manifest(

    V / "05B_classifier_prediction_lock.json",

    "bb19fdb9d578b15f7baf0ea2959264f312"
    "f9bb774763958c5148eebd98e08188"
)

load_manifest(

    V / "06D_contextual_prediction_lock.json",

    "d5f200cc7930fd40deebf6f87914460b"
    "5cde909880380c320d1391c33dec71de"
)

load_manifest(

    V / "08A_traditional_action_risk_manifest.json",

    "81a7431472e6c3bd6ec8c63491158f69"
    "db7a567498d6e53294a36390650c5bd1"
)

traditional_lock = load_manifest(

    V / "08A_traditional_action_risk_prediction_lock.json",

    "9e53bb079f0ac6f8fb10442dc36734595"
    "fbd479dff14f0b6b7d2c1a2c9676f58"
)

load_manifest(

    V / "08B_contextual_hierarchical_loss_manifest.json",

    "1a85f8526601f05ebaa01918333edcc1"
    "c9cd710016c96435c29acce7457c7611"
)

load_manifest(

    V / "08D_contextual_action_risk_inference_manifest.json",

    "2bc9e24cd2a41a3367307e5294448c488"
    "a8c2251654c66bb3d766998c5c7c414"
)

contextual_lock = load_manifest(

    V / "08D_contextual_action_risk_prediction_lock.json",

    "ec540982b8eb265718b501fd5ff4ed72f"
    "afde2d81d175508da9ebe9993b182e2"
)

for document in [

    traditional_lock,

    contextual_lock
]:

    check(

        "Action-risk predictions locked before outcomes",

        document["status"]
        == "PREDICTIONS_LOCKED"

        and document["gold_outcomes_loaded"]
        is False
    )

print("Traditional action-risk prediction lock: PASS")
print("Contextual action-risk prediction lock: PASS")


# ============================================================
# FROZEN TAXONOMY AND LOSS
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

parent_universe = set(PARENTS)

child_universe = set(CHILDREN)

check(

    "Original hierarchical dimensions",

    len(PARENTS) == len(PARENT_TARGETS) == 9

    and len(CHILDREN) == len(CHILD_TARGETS) == 40
)

mappings = []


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

                mappings.append(mapping)

        if parent_universe <= set(value):

            mapping = {}

            valid = True

            for parent in PARENTS:

                if not isinstance(

                    value[parent], list
                ):

                    valid = False
                    break

                for child in value[parent]:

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

            if valid and set(mapping) == child_universe:

                mappings.append(mapping)

        for item in value.values():

            recover_mapping(item)

    elif isinstance(value, list):

        if value and all(

            isinstance(item, dict)

            for item in value
        ):

            for ck, pk in [

                ("child", "parent"),

                ("child_label", "parent_label")
            ]:

                mapping = {}

                valid = True

                for item in value:

                    child = item.get(ck)

                    parent = item.get(pk)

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

                    mappings.append(mapping)

        for item in value:

            recover_mapping(item)


recover_mapping(taxonomy)

unique_mappings = {

    json.dumps(mapping, sort_keys=True)

    for mapping in mappings
}

check(

    "Unique frozen taxonomy mapping",

    len(unique_mappings) == 1
)

mapping = json.loads(
    next(iter(unique_mappings))
)

loss_path = frozen_file(
    "dshc_evaluation_metrics.py"
)

spec = importlib.util.spec_from_file_location(

    "extension_frozen_evaluation_metrics",

    loss_path
)

module = importlib.util.module_from_spec(
    spec
)

spec.loader.exec_module(module)

frozen_loss = module.hierarchical_decision_loss


def hierarchical_loss(gold, candidate, cost):

    result = frozen_loss(

        gold,

        candidate,

        mapping,

        backoff_cost=cost
    )

    loss = float(
        result["loss"]
    )

    check(

        "Valid frozen hierarchical loss",

        np.isfinite(loss)

        and 0 <= loss <= 1
    )

    return loss


child = CHILDREN[0]

check(

    "Exact child loss fixture",

    hierarchical_loss(

        {child},

        {child},

        0.5

    ) == 0.0
)

check(

    "Parent back-off loss fixture",

    hierarchical_loss(

        {child},

        {mapping[child]},

        0.5

    ) == 0.5
)

print("Original hierarchical loss implementation: VERIFIED")


# ============================================================
# ORIGINAL ACTION SELECTION
# ============================================================

def preferred_actions(

    fine_risk,

    parent_risk,

    fine,

    parent
):

    n = len(fine)

    actions = np.full(

        n,

        "REVIEW",

        dtype="<U6"
    )

    risks = np.full(

        n,

        np.nan
    )

    for risk, mask in [

        (fine_risk, fine),

        (parent_risk, parent)
    ]:

        check(

            "Eligible risk validity",

            risk.shape == (n,)

            and np.isfinite(
                risk[mask]
            ).all()

            and (

                (risk[mask] >= 0)

                & (risk[mask] <= 1)

            ).all()

            and np.isnan(
                risk[~mask]
            ).all()
        )

    both = fine & parent

    choose_fine = (

        (fine & ~parent)

        | (

            both

            & (fine_risk <= parent_risk)
        )
    )

    choose_parent = (

        (parent & ~fine)

        | (

            both

            & (parent_risk < fine_risk)
        )
    )

    actions[choose_fine] = "FINE"

    actions[choose_parent] = "PARENT"

    risks[choose_fine] = (

        fine_risk[choose_fine]
    )

    risks[choose_parent] = (

        parent_risk[choose_parent]
    )

    check(

        "Action eligibility reproduced",

        np.array_equal(

            actions != "REVIEW",

            fine | parent
        )
    )

    return actions, risks


def select_budget(

    preferred,

    risks,

    eligible,

    ids,

    percentage
):

    # Exact integer equivalent of ceil(coverage * n).

    required = (

        percentage * len(ids) + 99

    ) // 100

    available = np.flatnonzero(
        eligible
    )

    ranking = available[

        np.lexsort(

            (

                ids[available],

                risks[available]
            )
        )
    ]

    feasible = (

        len(ranking) >= required
    )

    retained = np.zeros(

        len(ids),

        dtype=bool
    )

    actions = np.full(

        len(ids),

        "REVIEW",

        dtype="<U6"
    )

    if feasible:

        retained[
            ranking[:required]
        ] = True

        actions[retained] = (

            preferred[retained]
        )

    check(

        "Exact automation budget",

        retained.sum()

        == (required if feasible else 0)
    )

    check(

        "Mandatory review preserved",

        not retained[~eligible].any()
    )

    return (

        required,

        feasible,

        retained,

        actions
    )


# ============================================================
# LOCK POLICIES BEFORE LOADING GOLD OUTCOMES
# ============================================================

jobs = []

decision_artifacts = []

candidate_cache = {}

heldout_ids = set()

heldout_groups = set()

print("\nGenerating fixed-coverage selective decisions")

for fold in FOLDS:

    n = EXPECTED_RECORDS[fold]

    traditional_risks = pd.read_csv(

        verified_source(

            EXT / "outputs/predictions/action_risk/traditional"

            / f"08A_action_risk_outer_{fold:02d}.csv"
        ),

        dtype=DTYPE
    )

    contextual_risks = pd.read_csv(

        verified_source(

            EXT / "outputs/predictions/action_risk/contextual"

            / f"08D_action_risk_outer_{fold:02d}.csv"
        ),

        dtype=DTYPE
    )

    risks = pd.concat(

        [
            traditional_risks,
            contextual_risks
        ],

        ignore_index=True
    )

    check(

        "Complete eight-configuration risk population",

        len(risks) == 8 * n

        and set(risks["configuration"])
        == set(CONFIGURATIONS)
    )

    traditional_predictions = pd.read_csv(

        verified_source(

            EXT / "outputs/predictions/coverage_aware"

            / f"05B_classifier_predictions_outer_{fold:02d}.csv"
        ),

        dtype=DTYPE
    )

    contextual_predictions = pd.read_csv(

        verified_source(

            EXT / "outputs/predictions/contextual"

            / f"06D_contextual_predictions_outer_{fold:02d}.csv"
        ),

        dtype=DTYPE
    )

    predictions = pd.concat(

        [

            traditional_predictions,

            contextual_predictions
        ],

        ignore_index=True
    )

    check(

        "Complete classifier predictions",

        len(predictions) == 8 * n

        and set(predictions["configuration"])
        == set(CONFIGURATIONS)
    )

    original = pd.read_csv(

        verified_source(

            IND / "outputs/predictions/locked"

            / f"test_outer_{fold:02d}_predictions.csv"
        ),

        usecols=[

            *META,

            "FINE_candidate",

            "PARENT_candidate",

            "S04_action",

            "S04_risk",

            "S05_action",

            "S05_risk"
        ],

        dtype=DTYPE
    )

    ids = set(
        original["requirementID"]
    )

    groups = set(
        original["leakage_group"]
    )

    check(

        "Outer fold requirement populations disjoint",

        not heldout_ids.intersection(ids)
    )

    check(

        "Outer fold leakage components disjoint",

        not heldout_groups.intersection(groups)
    )

    heldout_ids.update(ids)

    heldout_groups.update(groups)

    fold_decisions = []

    for configuration in CONFIGURATIONS:

        data = risks.loc[

            risks["configuration"].eq(
                configuration
            )

        ].copy().reset_index(drop=True)

        check(

            "Valid held-out risk role",

            data["role"].eq("test").all()

            and data["outer_fold"].eq(fold).all()

            and len(data) == n
        )

        reference = align(

            data,

            original
        )

        predicted = align(

            data,

            predictions.loc[

                predictions["configuration"].eq(
                    configuration
                )
            ]
        )

        check(

            "Classifier threshold preserved",

            np.array_equal(

                data[
                    "classification_threshold"
                ].to_numpy(dtype=float),

                predicted[
                    "classification_threshold"
                ].to_numpy(dtype=float)
            )
        )

        parent_predictions = boolean(

            predicted[

                [

                    f"pred__{target}"

                    for target in PARENT_TARGETS
                ]

            ].to_numpy()
        )

        child_predictions = boolean(

            predicted[

                [

                    f"pred__{target}"

                    for target in CHILD_TARGETS
                ]

            ].to_numpy()
        )

        fine = boolean(
            data["fine_eligible"]
        )

        parent = boolean(
            data["parent_eligible"]
        )

        automated = fine | parent

        check(

            "Fine eligibility reconstructed",

            np.array_equal(

                fine,

                child_predictions.any(axis=1)
            )
        )

        check(

            "Parent eligibility reconstructed",

            np.array_equal(

                parent,

                parent_predictions.any(axis=1)

                | fine
            )
        )

        check(

            "Automated eligibility reconstructed",

            np.array_equal(

                automated,

                boolean(
                    data["automated_eligible"]
                )
            )
        )

        fine_candidates = []

        parent_candidates = []

        for i in range(n):

            p = {

                label

                for label, flag in zip(

                    PARENTS,

                    parent_predictions[i]
                )

                if flag
            }

            c = {

                label

                for label, flag in zip(

                    CHILDREN,

                    child_predictions[i]
                )

                if flag
            }

            ancestors = {

                mapping[label]

                for label in c
            }

            fine_candidates.append(

                (c | (p - ancestors)) if c else set()
            )

            parent_candidates.append(

                p | ancestors
            )

        if configuration == "B02":

            check(

                "Original B02 fine candidates reproduced",

                all(

                    actual == set(json.loads(expected))

                    for actual, expected in zip(

                        fine_candidates,

                        reference["FINE_candidate"]
                    )
                )
            )

            check(

                "Original B02 parent candidates reproduced",

                all(

                    actual == set(json.loads(expected))

                    for actual, expected in zip(

                        parent_candidates,

                        reference["PARENT_candidate"]
                    )
                )
            )

        candidate_cache[

            (fold, configuration)

        ] = {

            "metadata": data[KEYS].copy(),

            "fine": fine,

            "parent": parent,

            "fine_candidates": fine_candidates,

            "parent_candidates": parent_candidates
        }

        requirement_ids = data[

            "requirementID"

        ].to_numpy(dtype=str)

        for policy, models in POLICIES.items():

            fine_column, parent_column = models

            preferred, preferred_risk = (

                preferred_actions(

                    data[
                        fine_column
                    ].to_numpy(dtype=float),

                    data[
                        parent_column
                    ].to_numpy(dtype=float),

                    fine,

                    parent
                )
            )

            if configuration == "B02":

                check(

                    f"B02 {policy} preferred actions reproduced",

                    np.array_equal(

                        preferred,

                        reference[
                            f"{policy}_action"
                        ].astype(str)
                    )
                )

                check(

                    f"B02 {policy} preferred risks reproduced",

                    np.allclose(

                        preferred_risk,

                        reference[
                            f"{policy}_risk"
                        ].to_numpy(dtype=float),

                        atol=1e-12,

                        rtol=0,

                        equal_nan=True
                    )
                )

            for percentage in COVERAGE:

                required, valid, retained, actions = (

                    select_budget(

                        preferred,

                        preferred_risk,

                        automated,

                        requirement_ids,

                        percentage
                    )
                )

                job_id = (

                    f"{configuration}_"

                    f"F{fold}_{policy}_"

                    f"C{percentage:03d}"
                )

                jobs.append({

                    "job_id": job_id,

                    "configuration":
                        configuration,

                    "outer_fold":
                        fold,

                    "policy":
                        policy,

                    "coverage_target":
                        percentage / 100,

                    "coverage_role":

                        "REGISTERED_GRID"

                        if percentage >= 60

                        else "DESCRIPTIVE_GRID",

                    "analysis_role":
                        "EXPLORATORY",

                    "population_records":
                        n,

                    "required_records":
                        required,

                    "eligible_records":

                        int(automated.sum()),

                    "maximum_coverage":

                        float(automated.mean()),

                    "selection_valid":
                        valid,

                    "retained_records":

                        int(retained.sum()),

                    "actual_coverage":

                        float(retained.mean())

                        if valid

                        else np.nan
                })

                detail = data[
                    KEYS
                ].copy()

                detail["job_id"] = job_id

                detail["policy"] = policy

                detail["coverage_target"] = (
                    percentage / 100
                )

                detail["preferred_action"] = (
                    preferred
                )

                detail["preferred_risk"] = (
                    preferred_risk
                )

                detail["retained"] = (
                    retained
                )

                detail["final_action"] = (
                    actions
                )

                fold_decisions.append(detail)

        print(

            f"Fold {fold} | "
            f"{configuration} | "
            f"Policy jobs=20 | PASS"
        )

    decision_frame = pd.concat(

        fold_decisions,

        ignore_index=True
    )

    check(

        "Complete fold decision population",

        len(decision_frame) == 160 * n
    )

    path = (

        P / f"08E_selective_decisions_outer_{fold:02d}.csv"
    )

    # Keep decisions in memory until all pre-outcome
    # selection checks have passed.

    decision_artifacts.append({

        "path": path,

        "frame": decision_frame
    })


# ============================================================
# VALIDATE AND SAVE COMPLETE DECISION LOCK
# ============================================================

check(

    "Complete held-out population",

    len(heldout_ids) == 1726

    and len(heldout_groups) == 75
)

jobs_frame = pd.DataFrame(jobs)

check(

    "Complete selective policy jobs",

    len(jobs_frame) == 480

    and jobs_frame["job_id"].is_unique
)

check(

    "Complete selective decision records",

    sum(

        len(item["frame"])

        for item in decision_artifacts

    ) == 276160
)

paired = jobs_frame.pivot(

    index=[

        "configuration",

        "outer_fold",

        "coverage_target"
    ],

    columns="policy",

    values=[

        "selection_valid",

        "retained_records"
    ]
)

check(

    "S04 and S05 feasibility matched",

    np.array_equal(

        paired[
            ("selection_valid", "S04")
        ],

        paired[
            ("selection_valid", "S05")
        ]
    )
)

check(

    "S04 and S05 automation budgets matched",

    np.array_equal(

        paired[
            ("retained_records", "S04")
        ],

        paired[
            ("retained_records", "S05")
        ]
    )
)

locked_files = []

for item in decision_artifacts:

    save_csv(

        item["path"],

        item["frame"]
    )

    locked_files.append(

        artifact(item["path"])
    )

jobs_path = (

    T / "08E_selective_policy_jobs.csv"
)

save_csv(

    jobs_path,

    jobs_frame
)

locked_files.append(

    artifact(jobs_path)
)

save_json(

    LOCK,

    {
        "research_name": "DSHC",

        "phase": 11,

        "status": "SELECTIVE_DECISIONS_LOCKED",

        "analysis_role": "EXPLORATORY",

        "configurations": CONFIGURATIONS,

        "policies": ["S04", "S05"],

        "coverage_grid": [

            value / 100

            for value in COVERAGE
        ],

        "primary_reference_coverage": 0.8,

        "policy_jobs": 480,

        "decision_records": 276160,

        "gold_outcomes_loaded": False,

        "additional_model_training": False,

        "exported_artifacts": locked_files
    }
)

lock_digest = sha256(LOCK)

for item in locked_files:

    check(

        "Decision artifact checksum verified",

        sha256(

            resolve(item["path"])

        ) == item["sha256"]
    )

print("\nAll selective decisions locked: PASS")
print("Gold outcomes loaded before decision lock: NO")


# ============================================================
# LOAD GOLD SUPERVISION AFTER DECISION LOCK
# ============================================================

evaluated_candidates = []

for fold in FOLDS:

    check(

        "Decision lock remains unchanged",

        sha256(LOCK) == lock_digest
    )

    gold_path = verified_source(

        IND / "outputs/validated/outer_test"

        / (
            f"test_outer_{fold:02d}_"
            "evaluation_supervision.csv"
        )
    )

    original = pd.read_csv(

        gold_path,

        usecols=[

            *META,

            "gold_children",

            "gold_child_cardinality",

            *[

                f"gold__{target}"

                for target in CHILD_TARGETS
            ],

            *[

                f"loss_{action}_{int(cost * 100):02d}"

                for action in ["FINE", "PARENT"]

                for cost in COSTS
            ]
        ],

        dtype=DTYPE
    )

    check(

        "Original gold outcome population",

        len(original) == EXPECTED_RECORDS[fold]

        and original["requirementID"].is_unique
    )

    for configuration in CONFIGURATIONS:

        cache = candidate_cache[

            (fold, configuration)
        ]

        data = cache["metadata"].copy()

        gold = align(

            data,

            original
        )

        child_matrix = boolean(

            gold[

                [

                    f"gold__{target}"

                    for target in CHILD_TARGETS
                ]

            ].to_numpy()
        )

        gold_sets = [

            {

                label

                for label, flag in zip(

                    CHILDREN,

                    row
                )

                if flag
            }

            for row in child_matrix
        ]

        check(

            "Original gold child sets reproduced",

            all(

                actual == set(json.loads(expected))

                for actual, expected in zip(

                    gold_sets,

                    gold["gold_children"]
                )
            )
        )

        gold_counts = np.array(

            [

                len(labels)

                for labels in gold_sets
            ],

            dtype=int
        )

        check(

            "Original cardinalities reproduced",

            np.array_equal(

                gold_counts,

                gold[
                    "gold_child_cardinality"
                ].to_numpy(dtype=int)
            )
        )

        data["gold_child_count"] = gold_counts

        data["fine_eligible"] = cache["fine"]

        data["parent_eligible"] = cache["parent"]

        for action in ["FINE", "PARENT"]:

            prefix = action.lower()

            eligible = cache[prefix]

            candidates = cache[

                f"{prefix}_candidates"
            ]

            emitted_children = np.zeros(

                len(data),

                dtype=int
            )

            emitted_labels = np.zeros(

                len(data),

                dtype=int
            )

            correct_children = np.zeros(

                len(data),

                dtype=int
            )

            losses = {

                cost: np.full(

                    len(data),

                    np.nan
                )

                for cost in COSTS
            }

            for i in np.flatnonzero(eligible):

                candidate = candidates[i]

                predicted_children = (

                    candidate & child_universe
                )

                emitted_children[i] = len(

                    predicted_children
                )

                emitted_labels[i] = len(

                    candidate
                )

                correct_children[i] = len(

                    predicted_children

                    & gold_sets[i]
                )

                for cost in COSTS:

                    losses[cost][i] = (

                        hierarchical_loss(

                            gold_sets[i],

                            candidate,

                            cost
                        )
                    )

            data[

                f"{action}_emitted_child_count"

            ] = emitted_children

            data[

                f"{action}_emitted_label_count"

            ] = emitted_labels

            data[

                f"{action}_correct_child_count"

            ] = correct_children

            for cost in COSTS:

                suffix = f"{int(cost * 100):02d}"

                column = (

                    f"loss_{action}_{suffix}"
                )

                data[column] = losses[cost]

                if configuration == "B02":

                    check(

                        f"B02 {column} reproduction",

                        np.allclose(

                            losses[cost][eligible],

                            gold[column].to_numpy(
                                dtype=float
                            )[eligible],

                            atol=1e-12,

                            rtol=0
                        )
                    )

        evaluated_candidates.append(data)

        print(

            f"Fold {fold} | "
            f"{configuration} | "
            "Outcome reconstruction=PASS"
        )

candidate_frame = pd.concat(

    evaluated_candidates,

    ignore_index=True
)

check(

    "Complete candidate outcome population",

    len(candidate_frame) == 13808

    and not candidate_frame.duplicated(
        KEYS
    ).any()
)

for configuration in CONFIGURATIONS:

    subset = candidate_frame.loc[

        candidate_frame["configuration"].eq(
            configuration
        )
    ]

    check(

        "Original total gold child occurrences",

        subset["gold_child_count"].sum() == 1939
    )


# ============================================================
# EVALUATE LOCKED SELECTIVE DECISIONS
# ============================================================

results = []

sensitivities = []

print("\nEvaluating locked selective policy decisions")

for fold in FOLDS:

    lock_item = next(

        item

        for item in locked_files

        if Path(item["path"]).name

        == (

            f"08E_selective_decisions_"
            f"outer_{fold:02d}.csv"
        )
    )

    decision_path = resolve(
        lock_item["path"]
    )

    check(

        "Locked decision file remains unchanged",

        sha256(decision_path)
        == lock_item["sha256"]
    )

    decisions = pd.read_csv(

        decision_path,

        dtype=DTYPE
    )

    grouped = decisions.groupby(

        "job_id",

        sort=False
    )

    for configuration in CONFIGURATIONS:

        supervision = candidate_frame.loc[

            candidate_frame["configuration"].eq(
                configuration
            )

            & candidate_frame["outer_fold"].eq(
                fold
            )

        ].copy().reset_index(drop=True)

        n = len(supervision)

        gold_count = int(

            supervision["gold_child_count"].sum()
        )

        selected_jobs = jobs_frame.loc[

            jobs_frame["configuration"].eq(
                configuration
            )

            & jobs_frame["outer_fold"].eq(
                fold
            )
        ]

        for job in selected_jobs.to_dict("records"):

            detail = align(

                supervision,

                grouped.get_group(
                    job["job_id"]
                ),

                KEYS
            )

            valid = bool(
                job["selection_valid"]
            )

            retained = boolean(

                detail["retained"]
            )

            actions = detail[
                "final_action"
            ].to_numpy(dtype=str)

            fine = actions == "FINE"

            parent = actions == "PARENT"

            count = int(retained.sum())

            check(

                "Retained action identity",

                np.array_equal(

                    retained,

                    fine | parent
                )

                and count == job["retained_records"]
            )

            check(

                "Only eligible actions selected",

                not (

                    fine

                    & ~boolean(
                        supervision["fine_eligible"]
                    )

                ).any()

                and not (

                    parent

                    & ~boolean(
                        supervision["parent_eligible"]
                    )

                ).any()
            )

            row = {

                **job,

                "gold_child_count": gold_count,

                "selective_risk": np.nan,

                "loss_sum": np.nan,

                "specificity": np.nan,

                "correct_child_recall": np.nan,

                "backoff_rate": np.nan,

                "review_rate": np.nan,

                "overall_decision_cost": np.nan,

                "emitted_child_count": np.nan,

                "emitted_label_count": np.nan,

                "correct_child_count": np.nan,

                "backoff_count": np.nan
            }

            loss_sums = {

                cost: np.nan

                for cost in COSTS
            }

            if not valid:

                check(

                    "Infeasible budget remains undefined",

                    count == 0
                )

            else:

                check(

                    "Achieved coverage reproduced",

                    count == job["required_records"]

                    and np.isclose(

                        count / n,

                        job["actual_coverage"],

                        atol=1e-12,

                        rtol=0
                    )
                )

                def selected_count(suffix):

                    return int(

                        supervision.loc[

                            fine,

                            f"FINE_{suffix}"

                        ].sum()

                        + supervision.loc[

                            parent,

                            f"PARENT_{suffix}"

                        ].sum()
                    )

                emitted_children = selected_count(

                    "emitted_child_count"
                )

                emitted_total = selected_count(

                    "emitted_label_count"
                )

                correct_children = selected_count(

                    "correct_child_count"
                )

                backoffs = int(
                    parent.sum()
                )

                for cost in COSTS:

                    suffix = f"{int(cost * 100):02d}"

                    values = np.concatenate([

                        supervision.loc[

                            fine,

                            f"loss_FINE_{suffix}"

                        ].to_numpy(dtype=float),

                        supervision.loc[

                            parent,

                            f"loss_PARENT_{suffix}"

                        ].to_numpy(dtype=float)
                    ])

                    check(

                        "Selected hierarchical losses available",

                        len(values) == count

                        and np.isfinite(values).all()

                        and (

                            (values >= 0)

                            & (values <= 1)

                        ).all()
                    )

                    loss_sums[cost] = float(
                        values.sum()
                    )

                primary_loss = loss_sums[0.5]

                row.update({

                    "selective_risk":

                        ratio(primary_loss, count),

                    "loss_sum":
                        primary_loss,

                    "specificity":

                        ratio(
                            emitted_children,
                            emitted_total
                        ),

                    "correct_child_recall":

                        ratio(
                            correct_children,
                            gold_count
                        ),

                    "backoff_rate":

                        ratio(backoffs, count),

                    "review_rate":

                        1 - count / n,

                    "overall_decision_cost":

                        (

                            primary_loss

                            + 0.5 * (n - count)

                        ) / n,

                    "emitted_child_count":
                        emitted_children,

                    "emitted_label_count":
                        emitted_total,

                    "correct_child_count":
                        correct_children,

                    "backoff_count":
                        backoffs
                })

            results.append(row)

            for backoff_cost in COSTS:

                for review_cost in COSTS:

                    loss_sum = loss_sums[
                        backoff_cost
                    ]

                    sensitivities.append({

                        **job,

                        "backoff_cost":
                            backoff_cost,

                        "review_cost":
                            review_cost,

                        "loss_sum":
                            loss_sum,

                        "selective_risk":

                            ratio(loss_sum, count)

                            if valid

                            else np.nan,

                        "overall_decision_cost":

                            (

                                loss_sum

                                + review_cost * (n - count)

                            ) / n

                            if valid

                            else np.nan
                    })

fold_metrics = pd.DataFrame(results)

fold_sensitivity = pd.DataFrame(
    sensitivities
)

check(

    "Complete fold selective metrics",

    len(fold_metrics) == 480
)

check(

    "Complete fold loss sensitivities",

    len(fold_sensitivity) == 4320
)


# ============================================================
# POOL ONLY FULLY FEASIBLE OUTER-FOLD COMPARISONS
# ============================================================

group_columns = [

    "configuration",

    "policy",

    "coverage_target",

    "coverage_role"
]

pooled = []

for identity, subset in fold_metrics.groupby(

    group_columns,

    sort=False
):

    check(

        "Three-fold pooled evaluation",

        len(subset) == 3
    )

    valid = bool(

        subset["selection_valid"].all()
    )

    n = int(

        subset["population_records"].sum()
    )

    row = dict(

        zip(group_columns, identity)
    )

    row.update({

        "analysis_role":
            "EXPLORATORY",

        "population_records":
            n,

        "selection_valid":
            valid,

        "valid_folds":

            int(
                subset["selection_valid"].sum()
            ),

        "maximum_pooled_coverage":

            subset["eligible_records"].sum() / n,

        "common_coverage_ceiling":

            float(
                subset["maximum_coverage"].min()
            ),

        "retained_records": np.nan,

        "actual_coverage": np.nan,

        "selective_risk": np.nan,

        "specificity": np.nan,

        "correct_child_recall": np.nan,

        "backoff_rate": np.nan,

        "review_rate": np.nan,

        "overall_decision_cost": np.nan
    })

    if valid:

        count = int(

            subset["retained_records"].sum()
        )

        loss_sum = float(

            subset["loss_sum"].sum()
        )

        row.update({

            "retained_records":
                count,

            "actual_coverage":
                count / n,

            "selective_risk":

                ratio(loss_sum, count),

            "specificity":

                ratio(

                    subset["emitted_child_count"].sum(),

                    subset["emitted_label_count"].sum()
                ),

            "correct_child_recall":

                ratio(

                    subset["correct_child_count"].sum(),

                    subset["gold_child_count"].sum()
                ),

            "backoff_rate":

                ratio(

                    subset["backoff_count"].sum(),

                    count
                ),

            "review_rate":

                1 - count / n,

            "overall_decision_cost":

                (

                    loss_sum

                    + 0.5 * (n - count)

                ) / n
        })

    pooled.append(row)

pooled_metrics = pd.DataFrame(pooled)

check(

    "Complete pooled selective profiles",

    len(pooled_metrics) == 160
)

pooled_sensitivity_rows = []

sensitivity_groups = group_columns + [

    "backoff_cost",

    "review_cost"
]

for identity, subset in fold_sensitivity.groupby(

    sensitivity_groups,

    sort=False
):

    check(

        "Three-fold loss sensitivity",

        len(subset) == 3
    )

    valid = bool(

        subset["selection_valid"].all()
    )

    row = dict(

        zip(sensitivity_groups, identity)
    )

    row["selection_valid"] = valid

    row["selective_risk"] = np.nan

    row["overall_decision_cost"] = np.nan

    row["analysis_role"] = "EXPLORATORY"

    if valid:

        n = int(

            subset["population_records"].sum()
        )

        count = int(

            subset["retained_records"].sum()
        )

        loss_sum = float(

            subset["loss_sum"].sum()
        )

        row["selective_risk"] = ratio(

            loss_sum,

            count
        )

        row["overall_decision_cost"] = (

            loss_sum

            + row["review_cost"] * (n - count)

        ) / n

    pooled_sensitivity_rows.append(row)

pooled_sensitivity = pd.DataFrame(

    pooled_sensitivity_rows
)

check(

    "Complete pooled loss sensitivity profiles",

    len(pooled_sensitivity) == 1440
)


# ============================================================
# MATCHED S04 AND S05 COMPARISONS
# ============================================================

comparisons = []

for identity, subset in pooled_metrics.groupby(

    [

        "configuration",

        "coverage_target",

        "coverage_role"
    ],

    sort=False
):

    check(

        "Complete matched policy pair",

        len(subset) == 2

        and set(subset["policy"])
        == {"S04", "S05"}
    )

    reference = subset.loc[

        subset["policy"].eq("S04")

    ].iloc[0]

    defect = subset.loc[

        subset["policy"].eq("S05")

    ].iloc[0]

    valid = bool(

        reference["selection_valid"]

        and defect["selection_valid"]
    )

    row = {

        "configuration":
            identity[0],

        "coverage_target":
            identity[1],

        "coverage_role":
            identity[2],

        "analysis_role":
            "EXPLORATORY",

        "selection_valid":
            valid,

        "actual_coverage":
            np.nan,

        "retained_records":
            np.nan,

        "S04_risk":
            np.nan,

        "S05_risk":
            np.nan,

        "risk_reduction":
            np.nan,

        "specificity_loss":
            np.nan,

        "correct_child_recall_loss":
            np.nan,

        "overall_cost_reduction":
            np.nan,

        "practical_point_criteria_met":
            False
    }

    if valid:

        check(

            "Matched retained counts",

            reference["retained_records"]

            == defect["retained_records"]
        )

        risk_reduction = (

            reference["selective_risk"]

            - defect["selective_risk"]
        )

        specificity_loss = (

            reference["specificity"]

            - defect["specificity"]
        )

        recall_loss = (

            reference["correct_child_recall"]

            - defect["correct_child_recall"]
        )

        row.update({

            "actual_coverage":

                reference["actual_coverage"],

            "retained_records":

                reference["retained_records"],

            "S04_risk":

                reference["selective_risk"],

            "S05_risk":

                defect["selective_risk"],

            "risk_reduction":
                risk_reduction,

            "specificity_loss":
                specificity_loss,

            "correct_child_recall_loss":
                recall_loss,

            "overall_cost_reduction":

                reference["overall_decision_cost"]

                - defect["overall_decision_cost"],

            "practical_point_criteria_met":

                risk_reduction >= 0.02

                and specificity_loss <= 0.05

                and recall_loss <= 0.02
        })

    comparisons.append(row)

comparison_frame = pd.DataFrame(
    comparisons
)

check(

    "Complete eight-configuration matched comparisons",

    len(comparison_frame) == 80
)


# ============================================================
# ORIGINAL PHASE 10 B02 RESULT REPRODUCTION
# ============================================================

historical = {

    0.1: (0.337883, 0.346504),

    0.2: (0.368996, 0.376201),

    0.3: (0.389744, 0.391667)
}

for coverage_target, expected in historical.items():

    row = comparison_frame.loc[

        comparison_frame["configuration"].eq("B02")

        & comparison_frame["coverage_target"].eq(

            coverage_target
        )

    ]

    check(

        "Unique original descriptive comparison",

        len(row) == 1
    )

    row = row.iloc[0]

    check(

        f"Original B02 risk reproduction at {coverage_target:.0%}",

        bool(row["selection_valid"])

        and np.allclose(

            [

                row["S04_risk"],

                row["S05_risk"]
            ],

            expected,

            atol=1e-6,

            rtol=0
        )
    )

primary_reference = comparison_frame.loc[

    comparison_frame["coverage_target"].eq(0.8)

].copy()

feasible_configurations = set(

    primary_reference.loc[

        primary_reference["selection_valid"],

        "configuration"
    ]
)

check(

    "Original B02 80 percent infeasibility preserved",

    "B02" not in feasible_configurations
)

check(

    "Five expected configurations feasible at 80 percent",

    feasible_configurations == {

        "R-B02",

        "R-B03",

        "X06_B05",

        "X06_UT",

        "X06_BT"
    }
)

print("\nOriginal B02 selective results reproduced: PASS")


# ============================================================
# SAVE ALL RESULTS
# ============================================================

save_csv(

    V / "08E_evaluated_action_candidates.csv",

    candidate_frame
)

save_csv(

    T / "08E_fold_selective_metrics.csv",

    fold_metrics
)

save_csv(

    T / "08E_pooled_selective_metrics.csv",

    pooled_metrics
)

save_csv(

    T / "08E_matched_selective_comparisons.csv",

    comparison_frame
)

save_csv(

    T / "08E_fold_loss_sensitivity.csv",

    fold_sensitivity
)

save_csv(

    T / "08E_pooled_loss_sensitivity.csv",

    pooled_sensitivity
)

check(

    "Original decision lock remains unchanged",

    sha256(LOCK) == lock_digest
)

save_csv(

    V / "08E_selective_evaluation_validation_checks.csv",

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

        "script": "08E",

        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "analysis_role": "EXPLORATORY",

        "classifier_configurations": 8,

        "heldout_requirements": 1726,

        "leakage_components": 75,

        "action_candidate_records": 13808,

        "policy_jobs": 480,

        "decision_records": 276160,

        "fold_selective_profiles": 480,

        "pooled_selective_profiles": 160,

        "matched_comparison_profiles": 80,

        "fold_loss_sensitivity_profiles": 4320,

        "pooled_loss_sensitivity_profiles": 1440,

        "coverage_80_feasible_configurations":

            sorted(feasible_configurations),

        "original_B02_results_reproduced": True,

        "gold_outcomes_loaded_after_decision_lock": True,

        "bootstrap_inference_completed": False,

        "formal_risk_guarantee": False,

        "original_phase10_preserved": True,

        "additional_model_training": False,

        "frozen_artifacts_modified": False,

        "decision_lock_sha256": lock_digest,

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

print("08E | FINAL COMPARATIVE SELECTIVE EVALUATION SUMMARY")

print("=" * 72)

print("Classifier configurations       : 8")
print("Held-out requirements           : 1726")
print("Leakage components              : 75")
print("Evaluated action candidates     : 13808")
print("Selective policy jobs           : 480")
print("Locked decision records         : 276160")
print("Pooled selective profiles       : 160")
print("Matched comparison profiles     : 80")
print("Pooled loss sensitivity profiles: 1440")
print("80% feasible configurations     : 5/8")

print(

    f"Validation checks               : "
    f"{len(CHECKS)}"
)

print(

    f"Failed validation checks        : "
    f"{failed}"
)

print("\nMATCHED SELECTIVE RESULTS AT 80% COVERAGE")

print(

    primary_reference[

        [

            "configuration",

            "selection_valid",

            "actual_coverage",

            "S04_risk",

            "S05_risk",

            "risk_reduction",

            "specificity_loss",

            "correct_child_recall_loss",

            "overall_cost_reduction",

            "practical_point_criteria_met"
        ]

    ].to_string(

        index=False,

        float_format=lambda value:
            f"{value:.6f}"
    )
)

print("\nMATCHED DESCRIPTIVE RISK REDUCTIONS")

descriptive = comparison_frame.loc[

    comparison_frame[
        "coverage_target"
    ].isin([0.1, 0.2, 0.3])
]

print(

    descriptive.pivot(

        index="configuration",

        columns="coverage_target",

        values="risk_reduction"

    ).to_string(

        float_format=lambda value:
            f"{value:.6f}"
    )
)

print("\nRESEARCH STATUS")

print("Selective hierarchical evaluation : COMPLETED")
print("Original B02 results              : REPRODUCED")
print("Matched coverage comparisons      : COMPLETED")
print("Loss sensitivity                  : COMPLETED")
print("Paired cluster inference          : PENDING")
print("AURC evaluation                   : PENDING")
print("Formal risk guarantee             : NOT ESTABLISHED")
print("Additional model training         : NO")
print("Original Phase 10 conclusions     : PRESERVED")
print("Research role                     : EXPLORATORY")
print("Frozen artifacts modified         : NO")

print("\nDECISION LOCK CHECKSUM")

print(lock_digest)

print("\nMANIFEST CHECKSUM")

print(sha256(MANIFEST))

print("\n" + "=" * 72)

print("08E | COMPARATIVE SELECTIVE EVALUATION COMPLETED")

print("=" * 72)
