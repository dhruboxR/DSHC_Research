from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json

import numpy as np
import pandas as pd


ROOT = Path.cwd()

EXT = ROOT / "experiments/research_extension"

V = EXT / "outputs/validated"
T = EXT / "outputs/tables"
R = EXT / "outputs/reports"

MANIFEST = V / "09_integrated_extended_findings_manifest.json"

CHECKS = []
SOURCES = {}
SAVED = []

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

N = 1726
COMPONENTS = 75

EXPECTED = {
    "01": "6810213b9d0127fe2484f2451adb4a0b15d96733559654e8f677c30f7cf2b564",
    "02": "84c8f665707e51d200ae037ef718fa4f83a55ca86779ccd672c4e946eb38ac66",
    "03": "adec8d2f904cbf6197070918a9c4dd04cd8da2bf58922610f4221367662976ff",
    "04": "e399d1d76cf14562117759cb2e410a077e97416193e617f8be73c62d11d09cc1",
    "05A": "add12d8cdb3bde8e08640d37982f9bfbd40be2e1b322c29e7d53cd1012e57cf4",
    "05C": "977191e3345a5916dad2ebb7ac35c2c37049a655c277174f241514370c1fef2d",
    "06E": "68498f6f3a384c77b580dd7981da3189e9648fb751202eb0347795867f71b4ce",
    "07E": "7d552bb47c0ac36d5a68d9d0220017187840762a26d4d9942688980706a4453c",
    "08E": "41b3a6f682d04f8c4923d80fc2b478c5d8aace04c3a936389e43fba248063728",
    "08F": "928908659d7206cd62d1150a422a8d703d0b68257f328165c627ffd99d1f9e3e"
}

PHASE10_HASH = (
    "2968afebc1fc318c4548d101d42b08ccb3"
    "bdffc7a6bae5338d262a3a16699e12"
)


# ============================================================
# 1. UTILITIES
# ============================================================

def check(name, condition):

    passed = bool(condition)

    CHECKS.append({
        "check": name,
        "passed": passed
    })

    if not passed:
        raise RuntimeError(name)


def sha256(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as handle:

        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


def relative(path):

    return str(
        Path(path).resolve().relative_to(ROOT)
    )


def register(path, expected):

    path = Path(path).resolve()

    check(
        f"Source exists: {relative(path)}",
        path.is_file()
    )

    digest = sha256(path)

    check(
        f"Source integrity: {relative(path)}",
        digest == expected
    )

    SOURCES[relative(path)] = digest

    return path


def read_json(path):

    return json.loads(
        Path(path).read_text()
    )


def save_csv(path, frame):

    with path.open("x") as handle:

        frame.to_csv(
            handle,
            index=False
        )

    SAVED.append(path)


def save_json(path, document):

    with path.open("x") as handle:

        json.dump(
            document,
            handle,
            indent=2,
            allow_nan=False
        )

        handle.write("\n")

    SAVED.append(path)


def save_text(path, text):

    with path.open("x") as handle:

        handle.write(text)

    SAVED.append(path)


def inventory_from(document):

    inventory = {}

    def add(path, digest):

        path = (ROOT / path).resolve()

        if path in inventory:

            check(
                f"Consistent registered digest: {path.name}",
                inventory[path] == digest
            )

        inventory[path] = digest

    def walk(value):

        if isinstance(value, dict):

            if (
                isinstance(value.get("path"), str)
                and isinstance(value.get("sha256"), str)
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
                ):

                    add(key, item)

                elif isinstance(item, (dict, list)):

                    walk(item)

        elif isinstance(value, list):

            for item in value:
                walk(item)

    walk(document)

    return inventory


def boolean(values):

    converted = (
        values.astype(str)
        .str.strip()
        .str.lower()
        .map({
            "true": True,
            "false": False,
            "1": True,
            "0": False
        })
    )

    check(
        f"Valid Boolean field: {values.name}",
        converted.notna().all()
    )

    return converted.astype(bool)


def subset(frame, **conditions):

    result = frame.copy()

    for column, value in conditions.items():

        check(
            f"Selection column available: {column}",
            column in result.columns
        )

        if isinstance(value, str):

            result = result.loc[
                result[column]
                .astype(str)
                .str.upper()
                .eq(value.upper())
            ]

        elif isinstance(value, float):

            result = result.loc[
                np.isclose(
                    result[column].astype(float),
                    value,
                    atol=1e-10,
                    rtol=0
                )
            ]

        else:

            result = result.loc[
                result[column].eq(value)
            ]

    return result.copy()


def single(frame, **conditions):

    result = subset(frame, **conditions)

    check(
        f"Unique profile: {conditions}",
        len(result) == 1
    )

    return result.iloc[0]


def complete_configurations(frame, name):

    check(
        f"Eight configurations: {name}",
        len(frame) == len(CONFIGURATIONS)
        and set(frame["configuration"])
        == set(CONFIGURATIONS)
    )


def numerical_match(a, b):

    return np.allclose(
        np.asarray(a, dtype=float),
        np.asarray(b, dtype=float),
        atol=1e-9,
        rtol=0,
        equal_nan=True
    )


def ordered(frame):

    return (
        frame.set_index("configuration")
        .loc[CONFIGURATIONS]
        .reset_index()
    )


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 11 | EXTENDED DSHC RESEARCH")
print("09 | INTEGRATED EXTENDED SCIENTIFIC FINDINGS")
print("=" * 72)


# ============================================================
# 2. ORIGINAL SCIENTIFIC CLOSURE AND SOURCE VERIFICATION
# ============================================================

check(
    "Integration not previously completed",
    not MANIFEST.exists()
)

closure = (
    ROOT / "experiments/independent_evaluation/"
    "outputs/validated/"
    "phase10_06_scientific_closure_manifest.json"
)

register(closure, PHASE10_HASH)

print("Original Phase 10 scientific closure: PASS")

TABLES = {}
MANIFESTS = {}

for stage, expected in EXPECTED.items():

    matches = [

        path

        for path in sorted(
            V.glob(f"{stage}_*manifest.json")
        )

        if sha256(path) == expected

    ]

    check(
        f"Unique verified manifest: {stage}",
        len(matches) == 1
    )

    path = register(
        matches[0],
        expected
    )

    MANIFESTS[stage] = relative(path)

    inventory = inventory_from(
        read_json(path)
    )

    stage_tables = 0

    for artifact, digest in sorted(
        inventory.items()
    ):

        if not (
            artifact.suffix == ".csv"
            and artifact.name.startswith(f"{stage}_")
            and "tables" in artifact.parts
            and "research_extension" in artifact.parts
            and "validation" not in artifact.name.lower()
        ):

            continue

        register(artifact, digest)

        check(
            f"Unique table: {artifact.name}",
            artifact.name not in TABLES
        )

        TABLES[artifact.name] = artifact

        stage_tables += 1

    print(
        f"Stage {stage} | "
        f"Verified result tables={stage_tables}"
    )

check(
    "All ten extension manifests verified",
    len(MANIFESTS) == 10
)

check(
    "All 57 registered result tables verified",
    len(TABLES) == 57
)

script = Path(__file__).resolve()

SOURCES[relative(script)] = sha256(script)


def table(name, required=None):

    check(
        f"Registered result table: {name}",
        name in TABLES
    )

    frame = pd.read_csv(TABLES[name])

    if required:

        check(
            f"Required schema: {name}",
            set(required).issubset(frame.columns)
        )

    return frame


# ============================================================
# 3. CLASSIFICATION FAILURE DECOMPOSITION
# ============================================================

failure = subset(
    table("01_failure_type_profiles.csv"),
    scope="POOLED"
)

check(
    "Failure decomposition population",
    int(failure["records"].sum()) == N
)

exact = int(
    single(
        failure,
        failure_type="EXACT_MATCH"
    )["records"]
)

empty = int(
    single(
        failure,
        failure_type="EMPTY_PREDICTION"
    )["records"]
)

errors = N - exact

check(
    "Original exact-set error count",
    errors == 1393
)

check(
    "Original empty prediction count",
    empty == 1265
)

label_failure = table(
    "01_child_label_failure_profiles.csv"
)

check(
    "Forty child categories",
    label_failure["child_label"].nunique() == 40
)

gold_occurrences = int(
    label_failure["gold_support"].sum()
)

missed_occurrences = int(
    label_failure["false_negatives"].sum()
)

supported_missed = int(
    label_failure["supported_but_missed"].sum()
)

absent_occurrences = int(
    label_failure[
        "absent_training_gold_occurrences"
    ].sum()
)

check(
    "Gold child occurrence count",
    gold_occurrences == 1939
)

check(
    "Missed gold occurrence count",
    missed_occurrences == 1586
)

check(
    "Supported omission reconciliation",
    supported_missed + absent_occurrences
    == missed_occurrences
)

failure_summary = pd.DataFrame([
    {
        "indicator": "heldout_requirements",
        "value": N
    },
    {
        "indicator": "exact_set_errors",
        "value": errors
    },
    {
        "indicator": "empty_predictions",
        "value": empty
    },
    {
        "indicator": "empty_share_of_exact_set_errors",
        "value": empty / errors
    },
    {
        "indicator": "gold_child_occurrences",
        "value": gold_occurrences
    },
    {
        "indicator": "missed_gold_occurrences",
        "value": missed_occurrences
    },
    {
        "indicator": "supported_gold_occurrences_missed",
        "value": supported_missed
    },
    {
        "indicator": "training_absent_gold_occurrences",
        "value": absent_occurrences
    },
    {
        "indicator": "supported_share_of_missed_occurrences",
        "value": supported_missed / missed_occurrences
    }
])

print("Classification failure reconciliation: PASS")


# ============================================================
# 4. COMPARATIVE CLASSIFICATION AND COVERAGE
# ============================================================

classification = subset(
    table("06E_classification_performance.csv"),
    scope="POOLED",
    level="CHILD"
)

coverage = table(
    "06E_coverage_summary.csv"
)

complete_configurations(
    classification,
    "pooled child classification"
)

complete_configurations(
    coverage,
    "automation eligibility"
)

check(
    "Complete classification population",
    classification["records"].eq(N).all()
)

check(
    "Complete coverage population",
    coverage["records"].eq(N).all()
)

coverage["coverage_80_feasible_all_folds"] = boolean(
    coverage["coverage_80_feasible_all_folds"]
)

check(
    "Coverage ceiling arithmetic",
    numerical_match(
        coverage["pooled_maximum_coverage"],
        coverage["automated_eligible"] / N
    )
)

classification_summary = classification[
    [
        "configuration",
        "records",
        "micro_precision",
        "micro_recall",
        "micro_f1",
        "macro_f1",
        "exact_set_accuracy",
        "empty_prediction_rate"
    ]
].merge(
    coverage.drop(columns="records"),
    on="configuration",
    validate="one_to_one"
)

classification_summary = ordered(
    classification_summary
)

baseline = single(
    classification_summary,
    configuration="B02"
)

traditional_tuned = single(
    classification_summary,
    configuration="R-B02"
)

contextual_tuned = single(
    classification_summary,
    configuration="X06_UT"
)

classification_summary["micro_f1_gain_vs_B02"] = (
    classification_summary["micro_f1"]
    - baseline["micro_f1"]
)

classification_summary["empty_rate_reduction_vs_B02"] = (
    baseline["empty_prediction_rate"]
    - classification_summary["empty_prediction_rate"]
)

classification_summary["coverage_gain_vs_B02"] = (
    classification_summary["pooled_maximum_coverage"]
    - baseline["pooled_maximum_coverage"]
)

classification_summary["analysis_role"] = "EXPLORATORY"

check(
    "Five configurations feasible at 80 percent",
    int(
        classification_summary[
            "coverage_80_feasible_all_folds"
        ].sum()
    ) == 5
)

check(
    "Original B02 empty prediction rate",
    numerical_match(
        baseline["empty_prediction_rate"],
        empty / N
    )
)

thresholds = table(
    "05A_selected_final_thresholds.csv"
)

check(
    "Six development threshold selections",
    len(thresholds) == 6
)

traditional_bootstrap = table(
    "05C_classifier_bootstrap_intervals.csv"
)

comparative_bootstrap = table(
    "06E_paired_bootstrap_intervals.csv"
)

threshold_gain = single(
    traditional_bootstrap,
    reference="B02",
    comparison="R-B02",
    metric="child_micro_f1_gain"
)

representation_gain = single(
    comparative_bootstrap,
    reference="R-B02",
    comparison="X06_UT",
    metric="child_micro_f1_gain"
)

check(
    "Threshold gain reproduced",
    numerical_match(
        threshold_gain["point_estimate"],
        traditional_tuned["micro_f1"]
        - baseline["micro_f1"]
    )
)

check(
    "Representation gain reproduced",
    numerical_match(
        representation_gain["point_estimate"],
        contextual_tuned["micro_f1"]
        - traditional_tuned["micro_f1"]
    )
)

check(
    "Threshold improvement interval available",
    threshold_gain["ci95_lower"] > 0
)

check(
    "Contextual improvement interval available",
    representation_gain["ci95_lower"] > 0
)

representation_intervals = subset(
    comparative_bootstrap,
    metric="child_micro_f1_gain"
)

rarity = table(
    "06E_rare_label_recall.csv"
)

check(
    "Rare-label profiles available",
    len(rarity) == 40
)

check(
    "Training-absent labels not recovered",
    subset(
        rarity,
        training_prevalence_band="ABSENT"
    )["label_recall"].eq(0).all()
)

print("Comparative classification reconciliation: PASS")


# ============================================================
# 5. DEFECT INFORMATION REDUNDANCY AND ORACLE
# ============================================================

correlations = table(
    "02_score_correlation_profiles.csv"
)

redundancy = single(
    correlations,
    scope="POOLED",
    score_1="E03",
    score_2="E04"
)

check(
    "High original estimator score correlation",
    redundancy["pearson"] > 0.99
)

oracle = table(
    "03_oracle_bootstrap_intervals.csv"
)

oracle["study"] = "GOLD_DEFECT_ORACLE"

alternatives = table(
    "04_bootstrap_intervals.csv"
)

alternatives["study"] = "ALTERNATIVE_DEFECT_VARIABLES"

oracle_summary = pd.concat(
    [
        oracle[
            [
                "study",
                "scope",
                "reference",
                "comparison",
                "point_estimate",
                "ci95_lower",
                "ci95_upper",
                "valid_replicates",
                "analysis_role"
            ]
        ],
        alternatives[
            [
                "study",
                "scope",
                "reference",
                "comparison",
                "point_estimate",
                "ci95_lower",
                "ci95_upper",
                "valid_replicates",
                "analysis_role"
            ]
        ]
    ],
    ignore_index=True
)

oracle_summary["positive_interval"] = (
    oracle_summary["ci95_lower"] > 0
)

check(
    "No positive oracle or alternative AP interval",
    not oracle_summary[
        "positive_interval"
    ].any()
)

oracle_pooled = single(
    oracle,
    scope="POOLED",
    reference="E03",
    comparison="E07"
)

print("Defect oracle and alternatives reconciliation: PASS")


# ============================================================
# 6. COMPARATIVE DEFECT-INFORMED ERROR PREDICTION
# ============================================================

defect_comparisons = table(
    "07E_matched_error_comparisons.csv"
)

defect_bootstrap = table(
    "07E_paired_defect_bootstrap.csv"
)

defect_summary = defect_comparisons.merge(
    defect_bootstrap[
        [
            "configuration",
            "scope",
            "point_estimate",
            "ci95_lower",
            "ci95_upper",
            "valid_replicates",
            "interval_available",
            "analysis_role"
        ]
    ],
    on=["configuration", "scope"],
    validate="one_to_one"
)

defect_summary = defect_summary.loc[
    defect_summary["scope"].isin(
        ["POOLED", "NONEMPTY"]
    )
].copy()

check(
    "Sixteen main defect comparisons",
    len(defect_summary) == 16
)

check(
    "Defect AP difference arithmetic",
    numerical_match(
        defect_summary["E04_AP"]
        - defect_summary["E03_AP"],
        defect_summary["AP_gain"]
    )
)

check(
    "Defect bootstrap point reproduction",
    numerical_match(
        defect_summary["AP_gain"],
        defect_summary["point_estimate"]
    )
)

defect_summary["interval_available"] = boolean(
    defect_summary["interval_available"]
)

defect_summary["interval_interpretation"] = np.select(
    [
        ~defect_summary["interval_available"],
        defect_summary["ci95_lower"] > 0,
        defect_summary["ci95_upper"] < 0
    ],
    [
        "INTERVAL_UNAVAILABLE",
        "POSITIVE_UNADJUSTED_INTERVAL",
        "NEGATIVE_UNADJUSTED_INTERVAL"
    ],
    default="INTERVAL_INCLUDES_ZERO"
)

defect_pooled = subset(
    defect_summary,
    scope="POOLED"
)

defect_nonempty = subset(
    defect_summary,
    scope="NONEMPTY"
)

complete_configurations(
    defect_pooled,
    "pooled error evaluation"
)

complete_configurations(
    defect_nonempty,
    "nonempty error evaluation"
)

negative_pooled = int(
    (defect_pooled["AP_gain"] < 0).sum()
)

positive_intervals = int(
    (
        defect_summary["interval_available"]
        & defect_summary["ci95_lower"].gt(0)
    ).sum()
)

check(
    "Six negative pooled AP differences",
    negative_pooled == 6
)

check(
    "No positive defect AP interval",
    positive_intervals == 0
)

defect_representation = table(
    "07E_representation_defect_increment.csv"
)

check(
    "Four matched representation comparisons",
    len(defect_representation) == 4
)

check(
    "Representation defect increment intervals include zero",
    (
        defect_representation["ci95_lower"].le(0)
        & defect_representation["ci95_upper"].ge(0)
    ).all()
)

print("Comparative defect inference reconciliation: PASS")


# ============================================================
# 7. SELECTIVE HIERARCHICAL EVALUATION
# ============================================================

selective = table(
    "08E_matched_selective_comparisons.csv"
)

selective_80 = subset(
    selective,
    coverage_target=0.8
)

inference_80 = table(
    "08F_coverage80_scientific_assessment.csv"
)

complete_configurations(
    selective_80,
    "80 percent selective outcomes"
)

complete_configurations(
    inference_80,
    "80 percent statistical inference"
)

selective_80["selection_valid"] = boolean(
    selective_80["selection_valid"]
)

inference_80["selection_valid"] = boolean(
    inference_80["selection_valid"]
)

selective_summary = selective_80.merge(
    inference_80[
        [
            "configuration",
            "selection_valid",
            "risk_reduction",
            "ci95_lower",
            "ci95_upper",
            "valid_replicates",
            "exploratory_evidence",
            "confirmatory_claim"
        ]
    ],
    on="configuration",
    suffixes=("", "_inference"),
    validate="one_to_one"
)

check(
    "Coverage feasibility reproduced",
    (
        selective_summary["selection_valid"]
        == selective_summary[
            "selection_valid_inference"
        ]
    ).all()
)

check(
    "Selective point estimates reproduced",
    numerical_match(
        selective_summary["risk_reduction"],
        selective_summary[
            "risk_reduction_inference"
        ]
    )
)

selective_summary = selective_summary.drop(
    columns=[
        "selection_valid_inference",
        "risk_reduction_inference"
    ]
)

feasible = selective_summary.loc[
    selective_summary["selection_valid"]
].copy()

check(
    "Five feasible selective configurations",
    len(feasible) == 5
)

check(
    "Matched retained population",
    feasible["retained_records"].eq(1382).all()
)

check(
    "Exact matched coverage",
    numerical_match(
        feasible["actual_coverage"],
        np.repeat(1382 / N, len(feasible))
    )
)

check(
    "Selective risk reduction arithmetic",
    numerical_match(
        feasible["S04_risk"] - feasible["S05_risk"],
        feasible["risk_reduction"]
    )
)

check(
    "Original practical risk threshold not met",
    feasible["risk_reduction"].lt(0.02).all()
)

check(
    "All available 80 percent intervals include zero",
    (
        feasible["ci95_lower"].le(0)
        & feasible["ci95_upper"].ge(0)
    ).all()
)

check(
    "No confirmatory claims",
    not boolean(
        selective_summary["confirmatory_claim"]
    ).any()
)

selective_summary = ordered(
    selective_summary
)

representation_risk = subset(
    table(
        "08F_representation_selective_bootstrap.csv"
    ),
    coverage_target=0.8
)

check(
    "Eight matched representation risk comparisons",
    len(representation_risk) == 8
)

contextual_risk_gain = single(
    representation_risk,
    traditional_configuration="R-B02",
    contextual_configuration="X06_UT",
    policy="S04"
)

traditional_policy = single(
    selective_summary,
    configuration="R-B02"
)

contextual_policy = single(
    selective_summary,
    configuration="X06_UT"
)

check(
    "Contextual hierarchical risk difference reproduced",
    numerical_match(
        contextual_risk_gain["point_estimate"],
        traditional_policy["S04_risk"]
        - contextual_policy["S04_risk"]
    )
)

check(
    "Positive contextual risk reduction interval",
    contextual_risk_gain["ci95_lower"] > 0
)

relative_risk_reduction = (
    contextual_risk_gain["point_estimate"]
    / traditional_policy["S04_risk"]
)

aurc = table(
    "08F_common_range_aurc.csv"
)

complete_configurations(
    aurc,
    "common-range AURC"
)

estimable_aurc = subset(
    aurc,
    status="ESTIMABLE"
)

check(
    "Available AURC intervals include zero",
    (
        estimable_aurc["ci95_lower"].le(0)
        & estimable_aurc["ci95_upper"].ge(0)
    ).all()
)

print("Selective statistical reconciliation: PASS")


# ============================================================
# 8. ORIGINAL PRIMARY SCIENTIFIC DECISIONS
# ============================================================

# Historical decisions reported in the completed Phase 10
# evaluation. They are carried forward without retesting,
# changing the original specifications, or reclassifying
# exploratory evidence as confirmatory evidence.

primary_decisions = pd.DataFrame([
    {
        "hypothesis": "H1",
        "primary_question": "Adjusted defect-error association",
        "original_status": "QUASI_COMPLETE_SEPARATION",
        "original_decision": "NOT_ESTIMABLE",
        "phase11_decision": "UNCHANGED",
        "analysis_role": "ORIGINAL_CONFIRMATORY"
    },
    {
        "hypothesis": "H2",
        "primary_question": "Incremental error detection AP",
        "original_status": "ESTIMABLE",
        "original_decision": (
            "REGISTERED_SUCCESS_CRITERIA_NOT_MET"
        ),
        "phase11_decision": "UNCHANGED",
        "analysis_role": "ORIGINAL_CONFIRMATORY"
    },
    {
        "hypothesis": "H3",
        "primary_question": "Hierarchical risk at 80% coverage",
        "original_status": "PRIMARY_COVERAGE_INFEASIBLE",
        "original_decision": "NOT_ESTIMABLE",
        "phase11_decision": "UNCHANGED",
        "analysis_role": "ORIGINAL_CONFIRMATORY"
    }
])


# ============================================================
# 9. INTEGRATED SCIENTIFIC FINDINGS
# ============================================================

findings = []


def finding(
    identifier,
    topic,
    observation,
    interpretation,
    source,
    role="EXPLORATORY"
):

    findings.append({
        "finding_id": identifier,
        "topic": topic,
        "observation": observation,
        "interpretation": interpretation,
        "source_table": source,
        "analysis_role": role
    })


finding(
    "F01",
    "Dominant classification failure",
    (
        f"{empty} of {errors} exact-set errors "
        f"({empty / errors:.2%}) were empty predictions."
    ),
    "Empty-set prediction is the dominant observed failure mode.",
    "01_failure_type_profiles.csv"
)

finding(
    "F02",
    "Training support and omissions",
    (
        f"{supported_missed} of {missed_occurrences} missed "
        f"gold occurrences had training support."
    ),
    (
        "Training-absent labels alone cannot explain "
        "the baseline omission problem."
    ),
    "01_child_label_failure_profiles.csv"
)

finding(
    "F03",
    "Threshold sensitivity",
    (
        f"Child micro-F1 increased by "
        f"{threshold_gain['point_estimate']:.6f} "
        f"with a 95% interval of "
        f"[{threshold_gain['ci95_lower']:.6f}, "
        f"{threshold_gain['ci95_upper']:.6f}]."
    ),
    (
        "Development-selected thresholds substantially "
        "improved the original TF-IDF classifier."
    ),
    "05C_classifier_bootstrap_intervals.csv"
)

finding(
    "F04",
    "Contextual representation",
    (
        f"Matched tuned contextual micro-F1 gain: "
        f"{representation_gain['point_estimate']:.6f}; "
        f"95% interval "
        f"[{representation_gain['ci95_lower']:.6f}, "
        f"{representation_gain['ci95_upper']:.6f}]."
    ),
    (
        "Contextual representations produced an additional "
        "observed improvement over tuned TF-IDF."
    ),
    "06E_paired_bootstrap_intervals.csv"
)

finding(
    "F05",
    "Automation feasibility",
    (
        f"Five of eight configurations supported "
        f"80% coverage in all outer folds. "
        f"Original B02 pooled ceiling: "
        f"{baseline['pooled_maximum_coverage']:.2%}."
    ),
    (
        "Recovering prediction availability makes higher "
        "automation coverage feasible, but does not "
        "establish acceptable decision risk."
    ),
    "06E_coverage_summary.csv"
)

finding(
    "F06",
    "Rare-label limitations",
    "All eight configurations had zero recall for training-absent labels.",
    (
        "Threshold tuning and contextual representation "
        "did not resolve unseen-label prediction."
    ),
    "06E_rare_label_recall.csv"
)

finding(
    "F07",
    "Defect score redundancy",
    (
        f"Original E03/E04 Pearson correlation: "
        f"{redundancy['pearson']:.6f}."
    ),
    (
        "Adding predicted non-conformance produced "
        "highly similar operational error scores."
    ),
    "02_score_correlation_profiles.csv"
)

finding(
    "F08",
    "Gold defect oracle",
    (
        f"Oracle AP difference: "
        f"{oracle_pooled['point_estimate']:.6f}; "
        f"95% interval "
        f"[{oracle_pooled['ci95_lower']:.6f}, "
        f"{oracle_pooled['ci95_upper']:.6f}]."
    ),
    (
        "Gold defect information did not establish "
        "incremental AP improvement under this oracle specification."
    ),
    "03_oracle_bootstrap_intervals.csv"
)

finding(
    "F09",
    "Alternative defect variables",
    (
        f"{len(alternatives)} paired exploratory "
        f"alternative-defect comparisons."
    ),
    (
        "No available alternative-defect AP interval "
        "established positive improvement."
    ),
    "04_bootstrap_intervals.csv"
)

finding(
    "F10",
    "Defect usefulness across classifier configurations",
    (
        f"{negative_pooled}/8 pooled AP changes were negative; "
        f"{positive_intervals}/16 pooled or nonempty "
        f"comparisons had a positive unadjusted interval."
    ),
    (
        "The lack of demonstrated incremental AP benefit "
        "persisted across the evaluated classifiers."
    ),
    "07E_paired_defect_bootstrap.csv"
)

finding(
    "F11",
    "Defect-informed hierarchical decisions",
    (
        f"Zero of {len(feasible)} feasible configurations "
        f"reached the 0.02 absolute risk-reduction target "
        f"at 80% coverage."
    ),
    (
        "The exploratory selective results did not support "
        "the original practical improvement target."
    ),
    "08F_coverage80_scientific_assessment.csv"
)

finding(
    "F12",
    "Contextual hierarchical risk reduction",
    (
        f"Matched S04 absolute risk reduction: "
        f"{contextual_risk_gain['point_estimate']:.6f}; "
        f"relative reduction: {relative_risk_reduction:.2%}; "
        f"95% interval "
        f"[{contextual_risk_gain['ci95_lower']:.6f}, "
        f"{contextual_risk_gain['ci95_upper']:.6f}]."
    ),
    (
        "The tuned contextual classifier reduced observed "
        "hierarchical decision risk relative to tuned TF-IDF "
        "at matched automation coverage."
    ),
    "08F_representation_selective_bootstrap.csv"
)

finding(
    "F13",
    "Coverage-risk trade-off",
    (
        f"{len(estimable_aurc)} configurations had "
        f"estimable common-range AURC intervals."
    ),
    (
        "None of the available AURC intervals demonstrated "
        "positive defect-informed improvement. Unequal "
        "integration ranges prohibit direct raw AURC ranking."
    ),
    "08F_common_range_aurc.csv"
)

finding(
    "F14",
    "Original scientific decisions",
    "H1 not estimable; H2 success criteria not met; H3 not estimable.",
    (
        "The original primary decisions remain unchanged "
        "after the exploratory research extension."
    ),
    relative(closure),
    role="ORIGINAL_CONFIRMATORY"
)

findings = pd.DataFrame(findings)


# ============================================================
# 10. RESEARCH LIMITATIONS
# ============================================================

limitations = pd.DataFrame(
    [
        (
            "L01", "External validity",
            "The evaluation uses one dataset and one "
            "registered primary population.",
            "Independent multi-dataset validation."
        ),
        (
            "L02", "Exploratory evaluation",
            "Phase 11 reuses a previously evaluated held-out population.",
            "Evaluate registered extensions on new unseen data."
        ),
        (
            "L03", "Multiple comparisons",
            "Extension intervals are exploratory and "
            "generally not multiplicity adjusted.",
            "Register a limited confirmatory comparison family."
        ),
        (
            "L04", "Class imbalance",
            "Rare child labels remain difficult to predict.",
            "Investigate independently evaluated rare-label methods."
        ),
        (
            "L05", "Training-absent labels",
            "All evaluated classifiers missed training-absent gold labels.",
            "Investigate methods supporting previously unseen labels."
        ),
        (
            "L06", "Association model separation",
            "The original adjusted H1 association was not estimable.",
            "Evaluate a separately registered suitable association model."
        ),
        (
            "L07", "Defect representation",
            "Available defect annotations cover a limited set of constructs.",
            "Investigate additional independently justified defect variables."
        ),
        (
            "L08", "Oracle availability",
            "Gold defect annotations are unavailable as operational inputs.",
            "Retain oracle results as diagnostic comparisons only."
        ),
        (
            "L09", "Contextual encoder",
            "The contextual extension uses one frozen DistilBERT checkpoint.",
            "Evaluate additional encoders on new data."
        ),
        (
            "L10", "Model selection",
            "Multiple configurations exhibit different metric trade-offs.",
            "Avoid declaring a new primary classifier using these results."
        ),
        (
            "L11", "Coverage interpretation",
            "Eligibility measures possible automation, "
            "not reliable or safe automation.",
            "Assess risk and review requirements at deployed coverage."
        ),
        (
            "L12", "Risk guarantees",
            "Empirical selective-risk estimates do not establish a formal guarantee.",
            "Study an independently validated risk-control framework."
        ),
        (
            "L13", "Cost assumptions",
            "Hierarchical backoff and review costs are specified analytical values.",
            "Validate cost assumptions with requirements practitioners."
        ),
        (
            "L14", "Bootstrap interpretation",
            "Cluster intervals are conditional on the existing "
            "models, population and outer-fold structure.",
            "Study retraining variability and independent datasets."
        ),
        (
            "L15", "AURC comparability",
            "Common feasible integration ranges differ between classifiers.",
            "Compare AURC only on identical coverage ranges."
        ),
        (
            "L16", "Artifact provenance",
            "The historical 05B manifest was regenerated and "
            "reconciled in 06CA; original model byte identity "
            "was not established.",
            "Preserve the original prediction locks and reconciliation record."
        )
    ],
    columns=[
        "limitation_id",
        "category",
        "limitation",
        "future_research"
    ]
)

check(
    "Fourteen integrated scientific findings",
    len(findings) == 14
)

check(
    "Sixteen documented limitations",
    len(limitations) == 16
)


# ============================================================
# 11. INTEGRATED RESULTS REPORT
# ============================================================

report = f"""
========================================================================
DSHC RESEARCH
PHASE 11 | EXTENDED DSHC RESEARCH
09 | INTEGRATED EXTENDED SCIENTIFIC FINDINGS
========================================================================

EVALUATION POPULATION

Held-out requirements: {N}
Leakage components: {COMPONENTS}
Classifier configurations: {len(CONFIGURATIONS)}
Outer evaluation folds: 3
Registered bootstrap replicates: 10000

ORIGINAL SCIENTIFIC EVALUATION

The original Phase 10 primary specification and scientific decisions
are preserved.

H1: NOT ESTIMABLE (quasi-complete separation).
H2: REGISTERED SUCCESS CRITERIA NOT MET.
H3: NOT ESTIMABLE (primary coverage infeasible).

No original primary hypothesis is replaced by Phase 11 evidence.

CLASSIFICATION FAILURE ANALYSIS

Original exact-set errors: {errors}
Empty predictions: {empty}
Empty predictions among errors: {empty / errors:.2%}
Gold child occurrences: {gold_occurrences}
Missed gold occurrences: {missed_occurrences}
Supported gold occurrences missed: {supported_missed}

THRESHOLD AND CONTEXTUAL REPRESENTATION

Original B02 child micro-F1:
    {baseline['micro_f1']:.6f}

Threshold-tuned R-B02 child micro-F1:
    {traditional_tuned['micro_f1']:.6f}

Threshold-tuned X06_UT child micro-F1:
    {contextual_tuned['micro_f1']:.6f}

B02 to R-B02 improvement:
    {threshold_gain['point_estimate']:.6f}

95% exploratory paired interval:
    [{threshold_gain['ci95_lower']:.6f},
     {threshold_gain['ci95_upper']:.6f}]

R-B02 to X06_UT improvement:
    {representation_gain['point_estimate']:.6f}

95% exploratory paired interval:
    [{representation_gain['ci95_lower']:.6f},
     {representation_gain['ci95_upper']:.6f}]

AUTOMATION COVERAGE

Original B02 eligibility ceiling:
    {baseline['pooled_maximum_coverage']:.2%}

R-B02 eligibility ceiling:
    {traditional_tuned['pooled_maximum_coverage']:.2%}

X06_UT eligibility ceiling:
    {contextual_tuned['pooled_maximum_coverage']:.2%}

Configurations feasible at 80% coverage:
    {len(feasible)}/8

Eligibility does not imply correctness or acceptable automation risk.

DEFECT-INFORMED ERROR PREDICTION

Negative pooled AP changes:
    {negative_pooled}/8

Positive unadjusted AP intervals:
    {positive_intervals}/16

Original E03/E04 Pearson correlation:
    {redundancy['pearson']:.6f}

Gold defect oracle and alternative defect evaluations did not
establish consistent incremental predictive improvement.

SELECTIVE HIERARCHICAL EVALUATION

Matched 80% target retains 1382 requirements.

R-B02 S04 hierarchical risk:
    {traditional_policy['S04_risk']:.6f}

X06_UT S04 hierarchical risk:
    {contextual_policy['S04_risk']:.6f}

Absolute hierarchical risk reduction:
    {contextual_risk_gain['point_estimate']:.6f}

Relative hierarchical risk reduction:
    {relative_risk_reduction:.2%}

95% exploratory paired interval:
    [{contextual_risk_gain['ci95_lower']:.6f},
     {contextual_risk_gain['ci95_upper']:.6f}]

No feasible configuration met the original 0.02 practical
defect-informed risk-reduction target at 80% coverage.

SCIENTIFIC INTERPRETATION

Development-selected classification thresholds and frozen contextual
representations substantially improved observed classification and
automation eligibility.

Predicted non-conformance did not demonstrate consistent incremental
benefit across the evaluated error estimators or selective policies.

The results do not establish equivalence, universal defect
irrelevance, a formal risk guarantee or external generalizability.

RESEARCH ROLE

Phase 10: Original confirmatory evaluation.
Phase 11: Exploratory extension on the existing held-out population.

No confirmatory claim is authorized for the extension.
No alternative configuration is selected as a new primary model.
No additional model training is performed by this integration.

========================================================================
""".strip() + "\n"


# ============================================================
# 12. EXPORT INTEGRATED ARTIFACTS
# ============================================================

T.mkdir(parents=True, exist_ok=True)
R.mkdir(parents=True, exist_ok=True)

outputs = {

    T / "09_classification_failure_summary.csv":
        failure_summary,

    T / "09_comparative_classifier_summary.csv":
        classification_summary,

    T / "09_classification_bootstrap_summary.csv":
        representation_intervals,

    T / "09_development_threshold_summary.csv":
        thresholds,

    T / "09_rare_label_summary.csv":
        rarity,

    T / "09_oracle_alternative_defect_summary.csv":
        oracle_summary,

    T / "09_comparative_defect_summary.csv":
        defect_summary,

    T / "09_representation_defect_summary.csv":
        defect_representation,

    T / "09_selective_coverage80_summary.csv":
        selective_summary,

    T / "09_representation_risk_summary.csv":
        representation_risk,

    T / "09_common_range_aurc_summary.csv":
        aurc,

    T / "09_original_primary_decisions.csv":
        primary_decisions,

    T / "09_integrated_scientific_findings.csv":
        findings,

    T / "09_research_limitations.csv":
        limitations
}

report_path = (
    R / "09_integrated_extended_findings_report.txt"
)

validation_path = (
    V / "09_integrated_validation_checks.csv"
)

for path in [
    *outputs,
    report_path,
    validation_path,
    MANIFEST
]:

    check(
        f"Output overwrite prohibited: {path.name}",
        not path.exists()
    )

# Recheck every source immediately before exporting.

for path, digest in SOURCES.items():

    check(
        f"Final source integrity: {path}",
        sha256(ROOT / path) == digest
    )

for path, frame in outputs.items():

    save_csv(path, frame)

save_text(report_path, report)

save_csv(
    validation_path,
    pd.DataFrame(CHECKS)
)

exported = [
    {
        "path": relative(path),
        "sha256": sha256(path)
    }
    for path in SAVED
]

manifest = {
    "research_name": "DSHC",
    "phase": 11,
    "script": "09_integrated_extended_findings.py",
    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),
    "analysis_role": "EXPLORATORY",
    "heldout_requirements": N,
    "leakage_components": COMPONENTS,
    "classifier_configurations": len(CONFIGURATIONS),
    "verified_extension_manifests": len(MANIFESTS),
    "verified_result_tables": len(TABLES),
    "integrated_result_tables": len(outputs),
    "integrated_scientific_findings": len(findings),
    "research_limitations": len(limitations),
    "bootstrap_replicates": 10000,
    "coverage_80_feasible_configurations": len(feasible),
    "practical_defect_risk_target_met_configurations": 0,
    "original_phase10_preserved": True,
    "original_primary_decisions_changed": False,
    "confirmatory_claims_authorized": False,
    "new_primary_classifier_selected": False,
    "additional_model_training_performed": False,
    "frozen_artifacts_modified": False,
    "validation_checks": len(CHECKS),
    "failed_validation_checks": 0,
    "original_closure_sha256": PHASE10_HASH,
    "source_manifests": MANIFESTS,
    "historical_primary_decision_source": (
        "Phase 10 reported scientific decisions carried forward"
    ),
    "source_artifacts": SOURCES,
    "exported_artifacts": exported
}

save_json(MANIFEST, manifest)


# ============================================================
# 13. FINAL TERMINAL SUMMARY
# ============================================================

print("\n" + "=" * 72)
print("09 | FINAL INTEGRATED EXTENDED FINDINGS SUMMARY")
print("=" * 72)

print("Held-out requirements          :", N)
print("Leakage components             :", COMPONENTS)
print("Classifier configurations      :", len(CONFIGURATIONS))
print("Extension manifests verified   :", len(MANIFESTS))
print("Source result tables verified  :", len(TABLES))
print("Integrated result tables       :", len(outputs))
print("Scientific findings            :", len(findings))
print("Research limitations           :", len(limitations))
print("Validation checks              :", len(CHECKS))
print("Failed validation checks       : 0")

print("\nCOMPARATIVE CLASSIFICATION")

print(
    classification_summary[
        [
            "configuration",
            "micro_f1",
            "macro_f1",
            "exact_set_accuracy",
            "empty_prediction_rate",
            "pooled_maximum_coverage",
            "coverage_80_feasible_all_folds"
        ]
    ].to_string(
        index=False,
        float_format=lambda value: f"{value:.6f}"
    )
)

print("\nPOOLED DEFECT-INFORMED AP DIFFERENCES")

print(
    ordered(defect_pooled)[
        [
            "configuration",
            "E03_AP",
            "E04_AP",
            "AP_gain",
            "ci95_lower",
            "ci95_upper"
        ]
    ].to_string(
        index=False,
        float_format=lambda value: f"{value:.6f}"
    )
)

print("\nSELECTIVE HIERARCHICAL RESULTS AT 80%")

print(
    selective_summary[
        [
            "configuration",
            "selection_valid",
            "S04_risk",
            "S05_risk",
            "risk_reduction",
            "ci95_lower",
            "ci95_upper"
        ]
    ].to_string(
        index=False,
        float_format=lambda value: f"{value:.6f}"
    )
)

print("\nCONTEXTUAL REPRESENTATION CONTRIBUTION")

print(
    "Absolute hierarchical risk reduction:",
    f"{contextual_risk_gain['point_estimate']:.6f}"
)

print(
    "Relative hierarchical risk reduction:",
    f"{relative_risk_reduction:.2%}"
)

print("\nORIGINAL PRIMARY SCIENTIFIC DECISIONS")

print(
    primary_decisions[
        [
            "hypothesis",
            "original_decision",
            "phase11_decision"
        ]
    ].to_string(index=False)
)

print("\nRESEARCH STATUS")
print("Integrated extended findings    : COMPLETED")
print("Original Phase 10 conclusions   : PRESERVED")
print("Negative findings               : PRESERVED")
print("Research limitations            : DOCUMENTED")
print("Additional model training       : NO")
print("New primary model selection     : NO")
print("Confirmatory claims             : PROHIBITED")
print("Publication artifacts           : PENDING")
print("Phase 11 scientific closure     : PENDING")
print("Frozen artifacts modified       : NO")

print("\nMANIFEST CHECKSUM")
print(sha256(MANIFEST))

print("\n" + "=" * 72)
print("09 | INTEGRATED EXTENDED FINDINGS COMPLETED")
print("=" * 72)
