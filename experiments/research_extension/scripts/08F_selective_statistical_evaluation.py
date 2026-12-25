import hashlib
import json

from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path.cwd().resolve()

EXT = ROOT / "experiments/research_extension"

V = EXT / "outputs/validated"

T = EXT / "outputs/tables"

F = EXT / "outputs/figures"

P = EXT / "outputs/predictions/selective"

MANIFEST = (
    V / "08F_selective_statistical_evaluation_manifest.json"
)

CONFIGURATIONS = [

    "B02",
    "R-B01",
    "R-B02",
    "R-B03",
    "X06_U05",
    "X06_B05",
    "X06_UT",
    "X06_BT"
]

REPRESENTATION_PAIRS = [

    ("B02", "X06_U05"),

    ("R-B01", "X06_B05"),

    ("R-B02", "X06_UT"),

    ("R-B03", "X06_BT")
]

FOLDS = [1, 2, 3]

POLICIES = ["S04", "S05"]

COVERAGE = np.arange(
    10, 101, 10
)

REGISTERED = COVERAGE >= 60

N_BOOTSTRAP = 10000

SEED = 2026

CONFIDENCE = 0.95

MINIMUM_VALID_FRACTION = 0.95

BATCH_SIZE = 128

META = [

    "requirementID",

    "projectID",

    "leakage_group",

    "outer_fold",

    "configuration"
]

DTYPE = {

    "requirementID": str,

    "projectID": str,

    "leakage_group": str
}

METRICS = [

    "selective_risk",

    "specificity",

    "correct_child_recall",

    "overall_decision_cost"
]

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

        f"Source available: {relative(path)}",

        path.is_file()
    )

    actual = sha256(path)

    check(

        f"Source verified: {relative(path)}",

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

                f"Consistent source hash: {relative(path)}",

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

        f"Manifest inventory available: {path.name}",

        len(inventory) > 0
    )

    INVENTORIES.append(
        inventory
    )

    return document


def verified_source(path):

    path = resolve(path)

    hashes = {

        inventory[path]

        for inventory in INVENTORIES

        if path in inventory
    }

    check(

        f"Unique source checksum: {relative(path)}",

        len(hashes) == 1
    )

    return register(

        path,

        next(iter(hashes))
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

        "Valid boolean encoding",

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


def divide(numerator, denominator):

    numerator, denominator = (

        np.broadcast_arrays(

            numerator,

            denominator
        )
    )

    result = np.full(

        numerator.shape,

        np.nan,

        dtype=float
    )

    np.divide(

        numerator,

        denominator,

        out=result,

        where=(denominator > 0)
    )

    return result


# ============================================================
# INITIAL VALIDATION
# ============================================================

print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 11 | EXTENDED DSHC RESEARCH")
print("08F | SELECTIVE STATISTICAL EVALUATION")
print("=" * 72)

destinations = [

    MANIFEST,

    T / "08F_paired_selective_bootstrap.csv",

    T / "08F_representation_selective_bootstrap.csv",

    T / "08F_common_range_aurc.csv",

    T / "08F_coverage80_scientific_assessment.csv",

    V / "08F_statistical_validation_checks.csv"
]

figure_names = [

    "08F_01_comparative_coverage_risk",

    "08F_02_defect_risk_reduction_80"
]

for name in figure_names:

    for extension in ["png", "pdf"]:

        destinations.append(

            F / f"{name}.{extension}"
        )

for path in destinations:

    check(

        f"Output does not exist: {path.name}",

        not path.exists()
    )


# ============================================================
# LOCKED SELECTIVE EVALUATION PROVENANCE
# ============================================================

previous = load_manifest(

    V / "08E_comparative_selective_evaluation_manifest.json",

    "41b3a6f682d04f8c4923d80fc2b478c5d"
    "8aace04c3a936389e43fba248063728"
)

lock = load_manifest(

    V / "08E_selective_decision_lock.json",

    "53e87d5ab9a909532f07806c6dab2658"
    "e19e7a90e7c5f8cd31920662298ecae7"
)

check(

    "Selective decisions locked before outcomes",

    lock["status"]
    == "SELECTIVE_DECISIONS_LOCKED"

    and lock["gold_outcomes_loaded"]
    is False
)

check(

    "Original result reproduction confirmed",

    previous["original_B02_results_reproduced"]
    is True
)

candidates = pd.read_csv(

    verified_source(

        V / "08E_evaluated_action_candidates.csv"
    ),

    dtype=DTYPE
)

pooled = pd.read_csv(

    verified_source(

        T / "08E_pooled_selective_metrics.csv"
    )
)

matched = pd.read_csv(

    verified_source(

        T / "08E_matched_selective_comparisons.csv"
    )
)

check(

    "Complete candidate population",

    len(candidates) == 13808

    and not candidates.duplicated(META).any()
)

check(

    "Complete inherited pooled profiles",

    len(pooled) == 160
)

check(

    "Complete inherited matched comparisons",

    len(matched) == 80
)

print("Selective evaluation integrity: PASS")
print("Decision lock integrity: PASS")


# ============================================================
# PAIRED CLUSTER BOOTSTRAP DESIGN
# ============================================================

rng = np.random.default_rng(SEED)

references = {}

draws = {}

cluster_sizes = {}

cluster_gold = {}

all_groups = set()

for fold in FOLDS:

    reference = candidates.loc[

        candidates["configuration"].eq("B02")

        & candidates["outer_fold"].eq(fold)

    ].copy().sort_values(

        "requirementID"

    ).reset_index(drop=True)

    groups = sorted(

        reference["leakage_group"].unique()
    )

    check(

        "Outer leakage components disjoint",

        not all_groups.intersection(groups)
    )

    all_groups.update(groups)

    k = len(groups)

    lookup = {

        group: index

        for index, group in enumerate(groups)
    }

    codes = reference[
        "leakage_group"
    ].map(lookup).to_numpy(dtype=int)

    sizes = np.bincount(

        codes,

        minlength=k
    )

    gold = np.bincount(

        codes,

        weights=reference[
            "gold_child_count"
        ].to_numpy(dtype=float),

        minlength=k
    )

    # Draw k leakage components with replacement.
    # The same draws are used for every configuration
    # and both selective policies.

    sampled = rng.multinomial(

        k,

        np.full(k, 1 / k),

        size=N_BOOTSTRAP
    )

    references[fold] = {

        "frame": reference,

        "codes": codes,

        "components": k
    }

    draws[fold] = sampled

    cluster_sizes[fold] = sizes

    cluster_gold[fold] = gold

    print(

        f"Outer fold {fold} | "
        f"Records={len(reference)} | "
        f"Components={k}"
    )

check(

    "Complete leakage component population",

    len(all_groups) == 75
)

check(

    "Original gold occurrence population",

    sum(

        values.sum()

        for values in cluster_gold.values()

    ) == 1939
)


# ============================================================
# RECOVER LOCKED PREFERRED DECISIONS
# ============================================================

ranked = {}

for fold in FOLDS:

    decision_path = verified_source(

        P / f"08E_selective_decisions_outer_{fold:02d}.csv"
    )

    decision_frame = pd.read_csv(

        decision_path,

        usecols=[

            *META,

            "policy",

            "coverage_target",

            "preferred_action",

            "preferred_risk"
        ],

        dtype=DTYPE
    )

    reference = references[fold]["frame"]

    codes = references[fold]["codes"]

    reference_ids = reference[
        "requirementID"
    ]

    for configuration in CONFIGURATIONS:

        outcomes = candidates.loc[

            candidates["configuration"].eq(
                configuration
            )

            & candidates["outer_fold"].eq(
                fold
            )
        ]

        check(

            "Candidate population identity",

            set(outcomes["requirementID"])

            == set(reference_ids)

            and outcomes["requirementID"].is_unique
        )

        outcomes = (

            outcomes.set_index("requirementID")

            .loc[reference_ids]

            .reset_index()
        )

        for column in [

            "projectID",

            "leakage_group",

            "gold_child_count"
        ]:

            check(

                f"Matched population field: {column}",

                np.array_equal(

                    outcomes[column],

                    reference[column]
                )
            )

        fine_eligible = boolean(

            outcomes["fine_eligible"]
        )

        parent_eligible = boolean(

            outcomes["parent_eligible"]
        )

        eligible = (

            fine_eligible | parent_eligible
        )

        for policy in POLICIES:

            # Preferred actions and risks precede the
            # coverage budget and are identical for
            # all ten jobs. Use the 10% job as source.

            subset = decision_frame.loc[

                decision_frame["configuration"].eq(
                    configuration
                )

                & decision_frame["policy"].eq(
                    policy
                )

                & decision_frame["coverage_target"].eq(
                    0.1
                )
            ]

            check(

                "Locked preferred decision identity",

                len(subset) == len(reference)

                and subset["requirementID"].is_unique

                and set(subset["requirementID"])
                == set(reference_ids)
            )

            subset = (

                subset.set_index("requirementID")

                .loc[reference_ids]

                .reset_index()
            )

            for column in [

                "projectID",

                "leakage_group",

                "outer_fold"
            ]:

                check(

                    f"Locked decision metadata: {column}",

                    np.array_equal(

                        subset[column],

                        reference[column]
                    )
                )

            action = subset[
                "preferred_action"
            ].to_numpy(dtype=str)

            risk = subset[
                "preferred_risk"
            ].to_numpy(dtype=float)

            fine = action == "FINE"

            parent = action == "PARENT"

            check(

                "Preferred action eligibility",

                np.array_equal(

                    fine | parent,

                    eligible
                )

                and not (fine & ~fine_eligible).any()

                and not (
                    parent & ~parent_eligible
                ).any()

                and np.isfinite(risk[eligible]).all()

                and np.isnan(risk[~eligible]).all()
            )

            ids = reference_ids.to_numpy(dtype=str)

            available = np.flatnonzero(
                eligible
            )

            order = available[

                np.lexsort(

                    (

                        ids[available],

                        risk[available]
                    )
                )
            ]

            # Each preferred action carries its
            # realized loss and label-count metrics.

            values = np.column_stack([

                np.where(

                    fine,

                    outcomes["loss_FINE_50"],

                    outcomes["loss_PARENT_50"]
                ),

                np.where(

                    fine,

                    outcomes[
                        "FINE_emitted_child_count"
                    ],

                    outcomes[
                        "PARENT_emitted_child_count"
                    ]
                ),

                np.where(

                    fine,

                    outcomes[
                        "FINE_emitted_label_count"
                    ],

                    outcomes[
                        "PARENT_emitted_label_count"
                    ]
                ),

                np.where(

                    fine,

                    outcomes[
                        "FINE_correct_child_count"
                    ],

                    outcomes[
                        "PARENT_correct_child_count"
                    ]
                )
            ])[order].astype(float)

            check(

                "Finite ranked action outcomes",

                np.isfinite(values).all()

                and len(order) > 0
            )

            ranked[

                (configuration, fold, policy)

            ] = {

                "codes": codes[order],

                "values": values
            }

    print(

        f"Fold {fold} | "
        "Locked policy rankings recovered"
    )


# ============================================================
# WEIGHTED COVERAGE SELECTION
# ============================================================

def evaluate_fold(
    record,
    component_weights,
    population_sizes
):

    weights = component_weights[

        :,

        record["codes"]
    ]

    cumulative = np.cumsum(

        weights,

        axis=1
    )

    required = (

        population_sizes[:, None]

        * COVERAGE[None, :]

        + 99

    ) // 100

    feasible = (

        cumulative[:, -1, None]

        >= required
    )

    # Determine the last retained ranked requirement
    # for every replicate and coverage level.
    #
    # A component sampled repeatedly contributes
    # repeated occurrences of each requirement.

    indices = np.empty(

        required.shape,

        dtype=int
    )

    for j in range(len(COVERAGE)):

        indices[:, j] = (

            cumulative

            < required[:, j, None]

        ).sum(axis=1)

    indices = np.minimum(

        indices,

        weights.shape[1] - 1
    )

    cumulative_at_cut = np.take_along_axis(

        cumulative,

        indices,

        axis=1
    )

    extra = (

        cumulative_at_cut

        - required
    )

    totals = np.full(

        (

            len(component_weights),

            len(COVERAGE),

            5
        ),

        np.nan
    )

    totals[:, :, 0] = required

    # Calculate weighted outcome sums without
    # repeatedly sorting the sampled requirements.

    for j in range(4):

        values = record["values"][:, j]

        sums = np.cumsum(

            weights * values[None, :],

            axis=1
        )

        selected = np.take_along_axis(

            sums,

            indices,

            axis=1
        )

        # Remove excess repeated occurrences of the
        # last retained requirement.

        selected -= (

            extra * values[indices]
        )

        totals[:, :, j + 1] = selected

    totals[~feasible] = np.nan

    return totals


def evaluate_configuration(

    configuration,

    component_draws
):

    b = len(component_draws[1])

    population = np.zeros(
        b,
        dtype=int
    )

    gold = np.zeros(
        b,
        dtype=float
    )

    policy_totals = {

        policy: np.zeros(

            (b, len(COVERAGE), 5),

            dtype=float
        )

        for policy in POLICIES
    }

    for fold in FOLDS:

        weights = component_draws[fold]

        fold_population = (

            weights @ cluster_sizes[fold]
        )

        fold_gold = (

            weights @ cluster_gold[fold]
        )

        population += fold_population

        gold += fold_gold

        for policy in POLICIES:

            record = ranked[

                (configuration, fold, policy)
            ]

            policy_totals[policy] += (

                evaluate_fold(

                    record,

                    weights,

                    fold_population
                )
            )

    output = {}

    for policy, totals in policy_totals.items():

        count = totals[:, :, 0]

        loss = totals[:, :, 1]

        child = totals[:, :, 2]

        emitted = totals[:, :, 3]

        correct = totals[:, :, 4]

        output[policy] = np.stack([

            divide(loss, count),

            divide(child, emitted),

            divide(
                correct,
                gold[:, None]
            ),

            divide(

                loss

                + 0.5 * (
                    population[:, None] - count
                ),

                population[:, None]
            )

        ], axis=-1)

    return output


# ============================================================
# REPRODUCE ORIGINAL POINT ESTIMATES
# ============================================================

point_draws = {

    fold: np.ones(

        (

            1,

            references[fold]["components"]
        ),

        dtype=int
    )

    for fold in FOLDS
}

points = {}

for configuration in CONFIGURATIONS:

    point = evaluate_configuration(

        configuration,

        point_draws
    )

    for policy in POLICIES:

        points[

            (configuration, policy)

        ] = point[policy][0]

        expected = pooled.loc[

            pooled["configuration"].eq(
                configuration
            )

            & pooled["policy"].eq(
                policy
            )

        ].sort_values(
            "coverage_target"
        )

        check(

            "Complete original coverage grid",

            len(expected) == 10

            and np.allclose(

                expected[
                    "coverage_target"
                ],

                COVERAGE / 100
            )
        )

        check(

            f"{configuration}/{policy}: "
            "original metric point estimates reproduced",

            np.allclose(

                point[policy][0],

                expected[
                    METRICS
                ].to_numpy(dtype=float),

                atol=1e-12,

                rtol=0,

                equal_nan=True
            )
        )

print("\nOriginal selective metric reproduction: 16/16 PASS")


# ============================================================
# PAIRED BOOTSTRAP EXECUTION
# ============================================================

boot = {}

for configuration in CONFIGURATIONS:

    collected = {

        policy: []

        for policy in POLICIES
    }

    for start in range(

        0,

        N_BOOTSTRAP,

        BATCH_SIZE
    ):

        stop = min(

            start + BATCH_SIZE,

            N_BOOTSTRAP
        )

        batch = {

            fold: draws[fold][start:stop]

            for fold in FOLDS
        }

        evaluated = evaluate_configuration(

            configuration,

            batch
        )

        for policy in POLICIES:

            collected[policy].append(

                evaluated[policy]
            )

    for policy in POLICIES:

        boot[

            (configuration, policy)

        ] = np.concatenate(

            collected[policy],

            axis=0
        )

        check(

            "Complete bootstrap metric matrix",

            boot[
                (configuration, policy)
            ].shape

            == (N_BOOTSTRAP, 10, 4)
        )

    print(

        f"{configuration} | "
        f"Bootstrap={N_BOOTSTRAP}/{N_BOOTSTRAP} | PASS"
    )


# ============================================================
# CONFIDENCE INTERVALS
# ============================================================

def interval(point, values):

    values = np.asarray(

        values,

        dtype=float
    )

    valid = values[
        np.isfinite(values)
    ]

    fraction = len(valid) / N_BOOTSTRAP

    available = (

        np.isfinite(point)

        and fraction >= MINIMUM_VALID_FRACTION
    )

    if not np.isfinite(point):

        status = "POINT_ESTIMATE_UNAVAILABLE"

    elif not available:

        status = "INSUFFICIENT_VALID_REPLICATES"

    else:

        status = "ESTIMABLE"

    lower = np.nan

    upper = np.nan

    if available:

        lower, upper = np.quantile(

            valid,

            [

                (1 - CONFIDENCE) / 2,

                1 - (1 - CONFIDENCE) / 2
            ]
        )

    return {

        "point_estimate":
            float(point),

        "ci95_lower":
            float(lower),

        "ci95_upper":
            float(upper),

        "requested_replicates":
            N_BOOTSTRAP,

        "valid_replicates":
            len(valid),

        "undefined_replicates":

            N_BOOTSTRAP - len(valid),

        "valid_fraction":
            fraction,

        "interval_available":
            bool(available),

        "status":
            status
    }


# ============================================================
# DEFECT-INFORMED POLICY DIFFERENCES
# ============================================================

metric_names = [

    "risk_reduction",

    "specificity_loss",

    "correct_child_recall_loss",

    "overall_cost_reduction"
]

paired_rows = []

for configuration in CONFIGURATIONS:

    point_difference = (

        points[(configuration, "S04")]

        - points[(configuration, "S05")]
    )

    boot_difference = (

        boot[(configuration, "S04")]

        - boot[(configuration, "S05")]
    )

    for j, percentage in enumerate(COVERAGE):

        inherited = matched.loc[

            matched["configuration"].eq(
                configuration
            )

            & matched["coverage_target"].eq(
                percentage / 100
            )
        ].iloc[0]

        check(

            "Matched risk difference reproduced",

            np.isclose(

                point_difference[j, 0],

                inherited["risk_reduction"],

                atol=1e-12,

                rtol=0,

                equal_nan=True
            )
        )

        for k, metric in enumerate(metric_names):

            result = interval(

                point_difference[j, k],

                boot_difference[:, j, k]
            )

            paired_rows.append({

                "configuration":
                    configuration,

                "coverage_target":
                    percentage / 100,

                "coverage_role":

                    "REGISTERED_GRID"

                    if percentage >= 60

                    else "DESCRIPTIVE_GRID",

                "metric":
                    metric,

                "analysis_role":
                    "EXPLORATORY",

                **result
            })

paired_frame = pd.DataFrame(
    paired_rows
)

check(

    "Complete paired metric inference profiles",

    len(paired_frame) == 320
)


# ============================================================
# MATCHED REPRESENTATION COMPARISONS
# ============================================================

representation_rows = []

for traditional, contextual in REPRESENTATION_PAIRS:

    for policy in POLICIES:

        point = (

            points[(traditional, policy)][:, 0]

            - points[(contextual, policy)][:, 0]
        )

        difference = (

            boot[(traditional, policy)][:, :, 0]

            - boot[(contextual, policy)][:, :, 0]
        )

        for j, percentage in enumerate(COVERAGE):

            representation_rows.append({

                "traditional_configuration":
                    traditional,

                "contextual_configuration":
                    contextual,

                "policy":
                    policy,

                "coverage_target":
                    percentage / 100,

                "metric":
                    "contextual_risk_reduction",

                "analysis_role":
                    "EXPLORATORY",

                **interval(

                    point[j],

                    difference[:, j]
                )
            })

representation_frame = pd.DataFrame(

    representation_rows
)

check(

    "Complete representation comparison profiles",

    len(representation_frame) == 80
)


# ============================================================
# COMMON-RANGE AURC
# ============================================================

aurc_rows = []

for configuration in CONFIGURATIONS:

    reference = points[

        (configuration, "S04")

    ][:, 0]

    defect = points[

        (configuration, "S05")

    ][:, 0]

    common = (

        REGISTERED

        & np.isfinite(reference)

        & np.isfinite(defect)
    )

    grid = COVERAGE[
        common
    ] / 100

    row = {

        "configuration":
            configuration,

        "common_grid_points":
            len(grid),

        "minimum_coverage":
            np.nan,

        "maximum_coverage":
            np.nan,

        "S04_aurc":
            np.nan,

        "S05_aurc":
            np.nan,

        "analysis_role":
            "EXPLORATORY"
    }

    if len(grid) < 2:

        result = interval(

            np.nan,

            np.full(
                N_BOOTSTRAP,
                np.nan
            )
        )

        result["status"] = (

            "INSUFFICIENT_COMMON_COVERAGE"
        )

    else:

        a = float(

            np.trapezoid(

                reference[common],

                x=grid
            )
        )

        b = float(

            np.trapezoid(

                defect[common],

                x=grid
            )
        )

        bootstrap_a = boot[

            (configuration, "S04")

        ][:, common, 0]

        bootstrap_b = boot[

            (configuration, "S05")

        ][:, common, 0]

        area_difference = np.trapezoid(

            bootstrap_a - bootstrap_b,

            x=grid,

            axis=1
        )

        result = interval(

            a - b,

            area_difference
        )

        row.update({

            "minimum_coverage":
                grid.min(),

            "maximum_coverage":
                grid.max(),

            "S04_aurc":
                a,

            "S05_aurc":
                b
        })

    row.update(result)

    aurc_rows.append(row)

aurc_frame = pd.DataFrame(
    aurc_rows
)

check(

    "Complete common-range AURC profiles",

    len(aurc_frame) == 8
)


# ============================================================
# EXPLORATORY ASSESSMENT AT 80 PERCENT
# ============================================================

assessment = []

for configuration in CONFIGURATIONS:

    reference = matched.loc[

        matched["configuration"].eq(
            configuration
        )

        & matched["coverage_target"].eq(0.8)

    ].iloc[0]

    result = paired_frame.loc[

        paired_frame["configuration"].eq(
            configuration
        )

        & paired_frame["coverage_target"].eq(0.8)

        & paired_frame["metric"].eq(
            "risk_reduction"
        )

    ].iloc[0]

    estimate = result["point_estimate"]

    lower = result["ci95_lower"]

    upper = result["ci95_upper"]

    available = bool(

        result["interval_available"]
    )

    if not np.isfinite(estimate):

        evidence = "COVERAGE_INFEASIBLE"

    elif not available:

        evidence = "INTERVAL_UNAVAILABLE"

    elif upper < 0:

        evidence = "EXPLORATORY_NEGATIVE_EFFECT"

    elif lower >= 0.02:

        evidence = "EXPLORATORY_PRACTICAL_EFFECT"

    elif lower > 0 and estimate >= 0.02:

        evidence = (

            "POSITIVE_EFFECT_PRACTICAL_POINT_ESTIMATE"
        )

    elif lower > 0:

        evidence = "POSITIVE_BELOW_PRACTICAL_TARGET"

    elif upper < 0.02:

        evidence = "PRACTICAL_TARGET_NOT_SUPPORTED"

    else:

        evidence = "INCONCLUSIVE"

    point_constraints = (

        bool(reference["selection_valid"])

        and estimate >= 0.02

        and reference["specificity_loss"] <= 0.05

        and reference[
            "correct_child_recall_loss"
        ] <= 0.02
    )

    assessment.append({

        "configuration":
            configuration,

        "coverage_target":
            0.8,

        "selection_valid":

            bool(reference["selection_valid"]),

        "risk_reduction":
            estimate,

        "ci95_lower":
            lower,

        "ci95_upper":
            upper,

        "valid_replicates":

            int(result["valid_replicates"]),

        "specificity_loss":

            reference["specificity_loss"],

        "correct_child_recall_loss":

            reference[
                "correct_child_recall_loss"
            ],

        "practical_point_criteria_met":
            point_constraints,

        "exploratory_evidence":
            evidence,

        "confirmatory_claim":
            False
    })

assessment_frame = pd.DataFrame(
    assessment
)


# ============================================================
# SAVE STATISTICAL TABLES
# ============================================================

save_csv(

    T / "08F_paired_selective_bootstrap.csv",

    paired_frame
)

save_csv(

    T / "08F_representation_selective_bootstrap.csv",

    representation_frame
)

save_csv(

    T / "08F_common_range_aurc.csv",

    aurc_frame
)

save_csv(

    T / "08F_coverage80_scientific_assessment.csv",

    assessment_frame
)


# ============================================================
# PUBLICATION FIGURES
# ============================================================

plt.rcParams.update({

    "font.size": 10,

    "axes.spines.top": False,

    "axes.spines.right": False,

    "axes.labelsize": 11
})

F.mkdir(
    parents=True,
    exist_ok=True
)


def save_figure(fig, name):

    for extension in ["png", "pdf"]:

        path = F / f"{name}.{extension}"

        check(

            "Figure output does not exist",

            not path.exists()
        )

        fig.savefig(

            path,

            dpi=350,

            bbox_inches="tight"
        )

        SAVED.append(path)

    plt.close(fig)


# Figure 1: Coverage-risk curves.

fig, axes = plt.subplots(

    2, 4,

    figsize=(15, 7),

    sharex=True,

    sharey=True
)

for ax, configuration in zip(

    axes.flat,

    CONFIGURATIONS
):

    for policy, color in [

        ("S04", "#345D7E"),

        ("S05", "#B05A40")
    ]:

        risk = points[

            (configuration, policy)

        ][:, 0]

        ax.plot(

            COVERAGE,

            risk,

            marker="o",

            markersize=3.5,

            linewidth=1.6,

            color=color,

            label=policy
        )

    ax.axvline(

        80,

        linestyle="--",

        linewidth=0.8,

        color="gray"
    )

    ax.set_title(
        configuration
    )

    ax.set_xlim(
        5, 105
    )

    ax.set_ylim(
        0, 1
    )

    ax.grid(

        axis="y",

        alpha=0.18
    )

for ax in axes[:, 0]:

    ax.set_ylabel(

        "Realized hierarchical risk"
    )

for ax in axes[1, :]:

    ax.set_xlabel(

        "Target coverage (%)"
    )

handles, labels = axes[0, 0].get_legend_handles_labels()

fig.legend(

    handles,

    labels,

    loc="upper center",

    ncol=2,

    frameon=False,

    bbox_to_anchor=(0.5, 1.01)
)

fig.tight_layout(

    rect=[0, 0, 1, 0.95]
)

save_figure(

    fig,

    "08F_01_comparative_coverage_risk"
)


# Figure 2: Defect effect at 80% coverage.

plot_data = assessment_frame.loc[

    assessment_frame["selection_valid"]

].copy().reset_index(drop=True)

fig, ax = plt.subplots(

    figsize=(8, 4.5)
)

for i, row in plot_data.iterrows():

    estimate = row["risk_reduction"]

    lower = row["ci95_lower"]

    upper = row["ci95_upper"]

    if np.isfinite(lower) and np.isfinite(upper):

        ax.hlines(

            i,

            lower,

            upper,

            color="#345D7E",

            linewidth=2
        )

    ax.scatter(

        estimate,

        i,

        color="#345D7E",

        s=35,

        zorder=3
    )

ax.axvline(

    0,

    color="black",

    linewidth=0.9
)

ax.axvline(

    0.02,

    color="#B05A40",

    linestyle="--",

    linewidth=1.2,

    label="Practical target: 0.02"
)

ax.set_yticks(

    np.arange(len(plot_data)),

    plot_data["configuration"]
)

ax.invert_yaxis()

ax.set_xlabel(

    "Risk reduction (S04 minus S05)"
)

ax.set_title(

    "Defect-informed selective risk at 80% coverage"
)

ax.legend(

    frameon=False,

    loc="best"
)

ax.grid(

    axis="x",

    alpha=0.2
)

fig.tight_layout()

save_figure(

    fig,

    "08F_02_defect_risk_reduction_80"
)


# ============================================================
# FINAL MANIFEST
# ============================================================

save_csv(

    V / "08F_statistical_validation_checks.csv",

    pd.DataFrame(CHECKS)
)

failed = sum(

    not item["passed"]

    for item in CHECKS
)

save_json(

    MANIFEST,

    {
        "research_name": "DSHC",

        "phase": 11,

        "script": "08F",

        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "analysis_role": "EXPLORATORY",

        "classifier_configurations": 8,

        "heldout_requirements": 1726,

        "leakage_components": 75,

        "bootstrap_replicates":
            N_BOOTSTRAP,

        "bootstrap_seed":
            SEED,

        "confidence_level":
            CONFIDENCE,

        "minimum_valid_fraction":
            MINIMUM_VALID_FRACTION,

        "paired_cluster_resampling": True,

        "outer_fold_stratification": True,

        "coverage_budget_reapplied_per_replicate": True,

        "identical_draws_across_configurations": True,

        "paired_selective_profiles": 320,

        "representation_comparison_profiles": 80,

        "common_range_aurc_profiles": 8,

        "aurc_convention":

            "Unnormalized trapezoidal area on "
            "feasible registered target coverage grid",

        "publication_figures": 2,

        "multiplicity_adjusted_confirmatory_claims": False,

        "additional_model_training": False,

        "original_phase10_preserved": True,

        "frozen_artifacts_modified": False,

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

print("08F | FINAL SELECTIVE STATISTICAL SUMMARY")

print("=" * 72)

print("Classifier configurations      : 8")
print("Held-out requirements          : 1726")
print("Leakage components             : 75")
print("Bootstrap replicates           : 10000")
print("Paired selective profiles      : 320")
print("Representation comparisons     : 80")
print("Common-range AURC profiles     : 8")
print("Publication figures            : 2")

print(

    f"Validation checks              : "
    f"{len(CHECKS)}"
)

print(

    f"Failed validation checks       : "
    f"{failed}"
)

print("\nSELECTIVE INFERENCE AT 80% COVERAGE")

print(

    assessment_frame.to_string(

        index=False,

        float_format=lambda value:
            f"{value:.6f}"
    )
)

print("\nCOMMON-RANGE AURC")

print(

    aurc_frame[

        [

            "configuration",

            "common_grid_points",

            "minimum_coverage",

            "maximum_coverage",

            "S04_aurc",

            "S05_aurc",

            "point_estimate",

            "ci95_lower",

            "ci95_upper",

            "valid_replicates",

            "status"
        ]

    ].to_string(

        index=False,

        float_format=lambda value:
            f"{value:.6f}"
    )
)

print("\nMATCHED REPRESENTATION INFERENCE AT 80%")

print(

    representation_frame.loc[

        representation_frame[
            "coverage_target"
        ].eq(0.8)

    ][

        [

            "traditional_configuration",

            "contextual_configuration",

            "policy",

            "point_estimate",

            "ci95_lower",

            "ci95_upper",

            "valid_replicates",

            "status"
        ]

    ].to_string(

        index=False,

        float_format=lambda value:
            f"{value:.6f}"
    )
)

print("\nRESEARCH STATUS")

print("Paired cluster inference       : COMPLETED")
print("Coverage-risk evaluation       : COMPLETED")
print("Common-range AURC              : COMPLETED")
print("Representation comparison      : COMPLETED")
print("Additional model training      : NO")
print("Original Phase 10 conclusions  : PRESERVED")
print("Confirmatory claims            : NOT AUTHORIZED")
print("Research role                  : EXPLORATORY")
print("Frozen artifacts modified      : NO")

print("\nMANIFEST CHECKSUM")

print(sha256(MANIFEST))

print("\n" + "=" * 72)

print("08F | SELECTIVE STATISTICAL EVALUATION COMPLETED")

print("=" * 72)
