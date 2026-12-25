from pathlib import Path
from fractions import Fraction

import argparse
import hashlib
import importlib.util
import json
import math
import sys

import numpy as np
import pandas as pd

from sklearn.metrics import average_precision_score


ROOT = Path.cwd()

WORK = ROOT / "experiments/independent_evaluation"

SCRIPTS = WORK / "scripts"
CONFIGS = WORK / "configs"
TABLES = WORK / "outputs/tables"
VALIDATED = WORK / "outputs/validated"

FREEZE = (
    ROOT /
    "dataset/preparation/outputs/frozen/DSHC_v1"
)

RELEASE = FREEZE / "DSHC_v1_release_manifest.json"

TEST_AUTH = (
    CONFIGS / "11_test_execution_authorization.json"
)

OUTCOME_MANIFEST = (
    VALIDATED / "phase10_outer_test_outcome_manifest.json"
)

PRIMARY_SOURCE = (
    SCRIPTS / "phase10_02B_statistical_inference.py"
)

PRIMARY_CONTRACT = (
    CONFIGS /
    "phase10_02B_statistical_inference_contract.json"
)

WEIGHTED_SOURCE = (
    SCRIPTS / "08B_weighted_association_sensitivity.py"
)

WEIGHTED_CONTRACT = (
    CONFIGS /
    "08B_weighted_association_sensitivity_contract.json"
)

CONTRACT = (
    CONFIGS /
    "phase10_02D_sensitivity_evaluation_contract.json"
)

CONTROLS = [
    "log_word_count",
    "gold_child_cardinality",
    "mean_gold_label_training_prevalence",
    "any_training_absent_gold_label"
]

CHECKS = []
GENERATED = []

SENSITIVITY_REGISTER = [
    ("SA01", "Unchanged text", "EVALUATION_ONLY"),
    ("SA02", "Consensus-preserved annotation", "PRIMARY_DEFECT_EVALUATION"),
    ("SA03", "Duplicate exclusion", "EVALUATION_ONLY"),
    ("SA04", "Conflict exclusion", "EVALUATION_ONLY"),
    ("SA05", "Pilot-inclusive population", "REQUIRES_SEPARATE_APPROVAL"),
    ("SA06", "Equal-component weighting", "EVALUATION_ONLY"),
    ("SA07", "Leave-one-component-out", "EVALUATION_ONLY"),
    ("SA08", "Training-supported labels", "EVALUATION_ONLY"),
    ("SA09", "Alternative defect training population", "REQUIRES_SEPARATE_APPROVAL"),
    ("SA10", "Backoff and review costs", "INTEGRATED_02C"),
    ("SA11", "Additional training seeds", "REQUIRES_SEPARATE_APPROVAL"),
    ("SA12", "Alternative defect variables", "REQUIRES_SEPARATE_APPROVAL")
]


def check(name, condition):

    passed = bool(condition)

    CHECKS.append({
        "check": name,
        "passed": passed
    })

    if not passed:
        raise RuntimeError(name)


def sha256(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def read_json(path):

    return json.loads(
        Path(path).read_text(encoding="utf-8")
    )


def resolve(path):

    path = Path(path)

    if not path.is_absolute():
        path = ROOT / path

    return path.resolve()


def relative(path):

    return str(
        Path(path).resolve().relative_to(ROOT)
    )


def save_table(frame, filename):

    path = TABLES / filename

    frame.to_csv(path, index=False)

    GENERATED.append(path)


def load_module(name, path):

    sys.path.insert(0, str(Path(path).parent))

    spec = importlib.util.spec_from_file_location(
        name,
        path
    )

    module = importlib.util.module_from_spec(spec)

    sys.modules[name] = module

    spec.loader.exec_module(module)

    return module


# ==========================================================
# Verify frozen sensitivity sources without loading records
# ==========================================================

def recover_membership_sources():

    check(
        "Frozen release identity verified",
        sha256(RELEASE) ==
        "a109f60d8e1aec0cf51440acf0724379a"
        "b0724a81796bf8dbb37790d8d81511b"
    )

    release = read_json(RELEASE)

    inventory = {
        Path(item["path"]): item["sha256"]
        for item in release["artifacts"]
    }

    def find_frozen(filename):

        matches = [
            path for path in inventory
            if path.name == filename
        ]

        check(
            f"Unique frozen source: {filename}",
            len(matches) == 1
        )

        path = FREEZE / matches[0]

        check(
            f"Frozen source checksum: {filename}",
            sha256(path) == inventory[matches[0]]
        )

        return path

    annotation = find_frozen(
        "02_sensitivity_population_membership.csv"
    )

    duplicates = find_frozen(
        "04_duplicate_sensitivity_membership.csv"
    )

    duplicate_summary = find_frozen(
        "04_duplicate_sensitivity_summary.csv"
    )

    annotation_columns = [
        "requirementID",
        "projectID",
        "isConforming_unchanged_text",
        "isConforming_consensus_preserved",
        "isConforming_unchanged_consensus_preserved"
    ]

    duplicate_columns = [
        "requirementID",
        "projectID",
        "all_primary",
        "exclude_global_duplicate_records",
        "exclude_global_classification_conflicts",
        "exclude_global_isConforming_conflicts",
        "exclude_global_annotation_conflicts",
        "one_record_per_normalized_text"
    ]

    for path, required in [
        (annotation, annotation_columns),
        (duplicates, duplicate_columns)
    ]:

        columns = pd.read_csv(
            path,
            nrows=0
        ).columns

        check(
            f"Frozen membership schema: {path.name}",
            set(required).issubset(columns)
        )

    return {
        "annotation": annotation,
        "duplicates": duplicates,
        "duplicate_summary": duplicate_summary,
        "annotation_columns": annotation_columns,
        "duplicate_columns": duplicate_columns
    }


# ==========================================================
# Reuse registered statistical procedures
# ==========================================================

def recover_modules():

    primary_contract = read_json(PRIMARY_CONTRACT)

    for path, digest in (
        primary_contract["source_artifacts"].items()
    ):

        check(
            f"Inherited statistical source verified: {path}",
            sha256(resolve(path)) == digest
        )

    primary = load_module(
        "dshc_primary_sensitivity_interface",
        PRIMARY_SOURCE
    )

    weighted = load_module(
        "dshc_weighted_sensitivity_interface",
        WEIGHTED_SOURCE
    )

    association, statistical, _, utilities = (
        primary.recover_utilities()
    )

    check(
        "Weighted association function recovered",
        callable(weighted.fit_weighted_adjusted)
    )

    return (
        primary,
        association,
        statistical,
        weighted,
        utilities
    )


# ==========================================================
# Membership alignment
# Only called during authorized empirical evaluation.
# ==========================================================

def boolean_membership(series):

    mapping = {
        "true": True,
        "false": False,
        "1": True,
        "0": False
    }

    values = series.astype(str).str.lower().map(mapping)

    check(
        f"Valid membership encoding: {series.name}",
        values.notna().all()
    )

    return values.to_numpy(dtype=bool)


def recover_subsets(frame, sources):

    annotation = pd.read_csv(
        sources["annotation"],
        usecols=sources["annotation_columns"],
        dtype={
            "requirementID": str,
            "projectID": str
        }
    )

    duplicates = pd.read_csv(
        sources["duplicates"],
        usecols=sources["duplicate_columns"],
        dtype={
            "requirementID": str,
            "projectID": str
        }
    )

    keys = ["requirementID", "projectID"]

    membership = frame[keys].copy()

    for table in [annotation, duplicates]:

        check(
            "Unique sensitivity membership identifiers",
            table["requirementID"].is_unique
        )

        membership = membership.merge(
            table,
            on=keys,
            how="left",
            validate="one_to_one",
            sort=False
        )

    check(
        "All held-out records aligned with membership",
        membership.notna().all().all()
        and membership[keys].equals(frame[keys])
    )

    def flag(column):

        return boolean_membership(
            membership[column]
        )

    check(
        "All held-out records belong to primary population",
        flag("all_primary").all()
    )

    consensus = flag(
        "isConforming_unchanged_consensus_preserved"
    )

    check(
        "Primary annotation sensitivity support reproduced",
        consensus.sum() == 1468
    )

    check(
        "Consensus-preserved unchanged subset reconciled",
        np.array_equal(
            consensus,
            flag("isConforming_unchanged_text")
            & flag("isConforming_consensus_preserved")
        )
    )

    summary = pd.read_csv(
        sources["duplicate_summary"]
    )

    for column in sources["duplicate_columns"][2:]:

        matching = summary.loc[
            summary["scope"].eq(column)
        ]

        check(
            f"Registered duplicate subset: {column}",
            len(matching) == 1
        )

        check(
            f"Duplicate population reproduced: {column}",
            flag(column).sum()
            == int(matching["records"].iloc[0])
        )

    return {
        "SA01_UNCHANGED_TEXT":
            flag("isConforming_unchanged_text"),

        "SA02_CONSENSUS_PRESERVED":
            flag("isConforming_consensus_preserved"),

        "SA02_UNCHANGED_CONSENSUS_PRESERVED":
            consensus,

        "SA03_EXCLUDE_DUPLICATES":
            flag("exclude_global_duplicate_records"),

        "SA03_ONE_RECORD_PER_NORMALIZED_TEXT":
            flag("one_record_per_normalized_text"),

        "SA04_EXCLUDE_CLASSIFICATION_CONFLICTS":
            flag("exclude_global_classification_conflicts"),

        "SA04_EXCLUDE_NONCONFORMANCE_CONFLICTS":
            flag("exclude_global_isConforming_conflicts"),

        "SA04_EXCLUDE_TASK_SPECIFIC_CONFLICTS":
            flag("exclude_global_classification_conflicts")
            & flag("exclude_global_isConforming_conflicts"),

        "SA04_EXCLUDE_ALL_ANNOTATION_CONFLICTS":
            flag("exclude_global_annotation_conflicts"),

        "SA08_TRAINING_SUPPORTED_LABELS":
            frame["any_training_absent_gold_label"]
            .eq(0).to_numpy()
    }


# ==========================================================
# Requirement and component weighting
# ==========================================================

def component_weights(frame):

    sizes = frame.groupby(
        ["outer_fold", "leakage_group"]
    )["requirementID"].transform("size")

    weights = 1.0 / sizes.to_numpy(dtype=float)

    sums = frame.assign(
        component_weight=weights
    ).groupby(
        ["outer_fold", "leakage_group"]
    )["component_weight"].sum()

    check(
        "Every leakage component has equal total weight",
        np.allclose(
            sums.to_numpy(),
            1.0,
            atol=1e-12,
            rtol=0
        )
    )

    return weights


# ==========================================================
# H3 matched selection under sensitivity populations
# ==========================================================

def make_policy_statistic(frame, primary):

    policies = {
        policy: primary.prepare_policy(frame, policy)
        for policy in ["S04", "S05"]
    }

    check(
        "Sensitivity policy eligibility matched",
        np.array_equal(
            policies["S04"]["eligible"],
            policies["S05"]["eligible"]
        )
    )

    folds = frame["outer_fold"].to_numpy()

    ids = frame[
        "requirementID"
    ].astype(str).to_numpy()

    def statistic(indices, weights, coverage):

        indices = np.asarray(indices, dtype=int)

        risks = {}

        for policy, data in policies.items():

            retained = []

            for fold in [1, 2, 3]:

                subset = indices[
                    folds[indices] == fold
                ]

                if not len(subset):
                    return np.nan, np.nan, np.nan

                required = math.ceil(
                    Fraction(str(coverage))
                    * len(subset)
                )

                available = subset[
                    data["eligible"][subset]
                ]

                if len(available) < required:
                    return np.nan, np.nan, np.nan

                ranking = np.lexsort((
                    np.arange(len(available)),
                    ids[available],
                    data["scores"][available]
                ))

                retained.extend(
                    available[
                        ranking[:required]
                    ].tolist()
                )

            selected = np.asarray(
                retained,
                dtype=int
            )

            risks[policy] = float(
                np.average(
                    data["losses"][selected],
                    weights=weights[selected]
                )
            )

        return (
            risks["S04"],
            risks["S05"],
            risks["S04"] - risks["S05"]
        )

    return statistic


# ==========================================================
# Evaluation-only subsets and influence diagnostics
# ==========================================================

def evaluate_sensitivities(
    frame,
    subsets,
    primary,
    association,
    weighted,
    statistical,
    replicates
):

    n = len(frame)

    full_indices = np.arange(n)

    unit_weights = np.ones(n)

    equal_weights = component_weights(frame)

    y = frame[
        "child_exact_set_error"
    ].to_numpy(dtype=int)

    e03 = frame[
        "E03_probability"
    ].to_numpy(dtype=float)

    e04 = frame[
        "E04_probability"
    ].to_numpy(dtype=float)

    policy_statistic = make_policy_statistic(
        frame,
        primary
    )

    def fit_h1(indices, supported=False):

        controls = (
            CONTROLS[:-1]
            if supported else CONTROLS
        )

        return association.fit_adjusted(
            frame.iloc[indices].reset_index(drop=True),
            exposure="non_conformance",
            outcome="child_exact_set_error",
            controls=controls,
            fold_indicators=True
        )

    def ap_difference(indices, weights):

        if len(np.unique(y[indices])) != 2:
            return np.nan

        return (
            average_precision_score(
                y[indices],
                e04[indices],
                sample_weight=weights[indices]
            )
            -
            average_precision_score(
                y[indices],
                e03[indices],
                sample_weight=weights[indices]
            )
        )

    def point_profile(name, indices, supported=False):

        if len(indices) == 0:

            return {
                "analysis": name,
                "records": 0,
                "H1_status": "EMPTY_SUBSET"
            }

        h1 = fit_h1(
            indices,
            supported=supported
        )

        risk04, risk05, reduction = policy_statistic(
            indices,
            unit_weights,
            0.8
        )

        _, _, descriptive = policy_statistic(
            indices,
            unit_weights,
            0.2
        )

        return {
            "analysis": name,
            "records": len(indices),
            "components": frame.iloc[
                indices
            ]["leakage_group"].nunique(),

            "classification_error_rate":
                float(y[indices].mean()),

            "H1_model": (
                "A05_SUPPORTED"
                if supported else "A02"
            ),

            "H1_status": h1["status"],
            "H1_risk_difference": h1["risk_difference"],

            "H2_AP_gain": ap_difference(
                indices,
                unit_weights
            ),

            "H3_S04_risk_at_80": risk04,
            "H3_S05_risk_at_80": risk05,
            "H3_risk_reduction_at_80": reduction,

            "H3_descriptive_risk_reduction_at_20":
                descriptive
        }

    rows = [
        point_profile(
            "PRIMARY_REFERENCE",
            full_indices
        )
    ]

    for name, mask in subsets.items():

        indices = np.flatnonzero(mask)

        rows.append(
            point_profile(
                name,
                indices,
                supported=(
                    name == "SA08_TRAINING_SUPPORTED_LABELS"
                )
            )
        )

        print(
            f"Sensitivity {name}: "
            f"{len(indices)} records"
        )

    # Leave-one-component-out influence diagnostics.
    influence = []

    components = frame[
        "leakage_group"
    ].astype(str).to_numpy()

    for component in sorted(set(components)):

        indices = np.flatnonzero(
            components != component
        )

        record = point_profile(
            f"SA07_EXCLUDE_{component}",
            indices
        )

        record["excluded_component"] = component

        record["excluded_records"] = int(
            np.sum(components == component)
        )

        influence.append(record)

    # Equal-component weight sensitivity.
    def weighted_h1(indices):

        result = weighted.fit_weighted_adjusted(
            frame.iloc[indices].reset_index(drop=True),
            "non_conformance",
            "child_exact_set_error",
            CONTROLS,
            equal_weights[indices],
            association,
            fold_indicators=True
        )

        if result["status"] != "ESTIMABLE":
            return np.nan

        return result["risk_difference"]

    def weighted_h2(indices):

        return ap_difference(
            indices,
            equal_weights
        )

    def weighted_h3(indices):

        return policy_statistic(
            indices,
            equal_weights,
            0.8
        )[2]

    weighted_results = []

    for hypothesis, statistic in [
        ("H1", weighted_h1),
        ("H2", weighted_h2),
        ("H3", weighted_h3)
    ]:

        print(
            f"Equal-component inference: {hypothesis}"
        )

        result = primary.infer_statistic(
            frame,
            statistic,
            statistical,
            replicates
        )

        result["hypothesis"] = hypothesis

        result["weighting"] = "EQUAL_COMPONENT"

        result["analysis_role"] = "SECONDARY_SENSITIVITY"

        weighted_results.append(result)

    return (
        pd.DataFrame(rows),
        pd.DataFrame(influence),
        pd.DataFrame(weighted_results)
    )


# ==========================================================
# Synthetic fixture
# ==========================================================

def synthetic_subsets(frame):

    n = len(frame)

    indices = np.arange(n)

    return {
        "SA01_UNCHANGED_TEXT":
            indices % 7 != 0,

        "SA02_CONSENSUS_PRESERVED":
            indices % 6 != 0,

        "SA02_UNCHANGED_CONSENSUS_PRESERVED":
            (indices % 7 != 0) & (indices % 6 != 0),

        "SA03_EXCLUDE_DUPLICATES":
            indices % 9 != 0,

        "SA03_ONE_RECORD_PER_NORMALIZED_TEXT":
            indices % 10 != 0,

        "SA04_EXCLUDE_CLASSIFICATION_CONFLICTS":
            indices % 11 != 0,

        "SA04_EXCLUDE_NONCONFORMANCE_CONFLICTS":
            indices % 13 != 0,

        "SA04_EXCLUDE_TASK_SPECIFIC_CONFLICTS":
            (indices % 11 != 0) & (indices % 13 != 0),

        "SA04_EXCLUDE_ALL_ANNOTATION_CONFLICTS":
            (indices % 11 != 0)
            & (indices % 13 != 0)
            & (indices % 17 != 0),

        "SA08_TRAINING_SUPPORTED_LABELS":
            frame["any_training_absent_gold_label"]
            .eq(0).to_numpy()
    }


# ==========================================================
# Main
# ==========================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--execute",
        action="store_true"
    )

    parser.add_argument("--authorization-sha256")
    parser.add_argument("--outcome-manifest-sha256")

    args = parser.parse_args()

    print("=" * 72)
    print("DSHC RESEARCH")
    print("PHASE 10 | INDEPENDENT EMPIRICAL EVALUATION")
    print("02D | SENSITIVITY ANALYSIS INTEGRATION")
    print("=" * 72)

    if not args.execute:

        check(
            "Outer test authorization absent",
            not TEST_AUTH.exists()
        )

        check(
            "Empirical outcomes absent",
            not OUTCOME_MANIFEST.exists()
        )

    else:

        check(
            "Explicit sensitivity execution authorization",
            args.authorization_sha256 is not None
            and sha256(TEST_AUTH)
            == args.authorization_sha256
        )

        authorization = read_json(TEST_AUTH)

        check(
            "Sensitivity runner checksum bound",
            authorization["sensitivity_runner_sha256"]
            == sha256(Path(__file__))
        )

        check(
            "Sensitivity contract checksum bound",
            authorization["sensitivity_runner_contract_sha256"]
            == sha256(CONTRACT)
        )

        contract = read_json(CONTRACT)

        for path, digest in contract["source_artifacts"].items():

            check(
                f"Sensitivity source verified: {path}",
                sha256(resolve(path)) == digest
            )

    sources = recover_membership_sources()

    primary, association, statistical, weighted, utilities = (
        recover_modules()
    )

    if args.execute:

        frame, _ = primary.recover_empirical_frame(args)

        frame = frame.reset_index(drop=True)

        subsets = recover_subsets(
            frame,
            sources
        )

        replicates = 10000

        mode = "empirical"

    else:

        frame = primary.synthetic_fixture()

        subsets = synthetic_subsets(frame)

        replicates = 100

        mode = "synthetic"

    subset_results, influence, weighted_results = (
        evaluate_sensitivities(
            frame,
            subsets,
            primary,
            association,
            weighted,
            statistical,
            replicates
        )
    )

    check(
        "Eleven subset profiles including primary reference",
        len(subset_results) == 11
    )

    check(
        "All three weighted hypothesis profiles",
        len(weighted_results) == 3
    )

    check(
        "One influence profile per leakage component",
        len(influence)
        == frame["leakage_group"].nunique()
    )

    if not args.execute:

        h3 = weighted_results.loc[
            weighted_results["hypothesis"].eq("H3")
        ].iloc[0]

        check(
            "Weighted H3 controlled result reproduced",
            np.isclose(
                h3["point_estimate"],
                0.25
            )
        )

    register = pd.DataFrame(
        SENSITIVITY_REGISTER,
        columns=[
            "sensitivity_id",
            "analysis",
            "implementation_status"
        ]
    )

    prefix = f"phase10_02D_{mode}"

    save_table(
        subset_results,
        f"{prefix}_subset_results.csv"
    )

    save_table(
        influence,
        f"{prefix}_component_influence.csv"
    )

    save_table(
        weighted_results,
        f"{prefix}_equal_component_inference.csv"
    )

    save_table(
        register,
        f"{prefix}_sensitivity_register.csv"
    )

    pd.DataFrame(CHECKS).to_csv(
        VALIDATED /
        f"{prefix}_validation_checks.csv",
        index=False
    )

    if not args.execute:

        source_paths = [
            Path(__file__),
            RELEASE,

            PRIMARY_SOURCE,
            PRIMARY_CONTRACT,

            WEIGHTED_SOURCE,
            WEIGHTED_CONTRACT,

            CONFIGS /
            "phase10_02C_secondary_evaluation_contract.json",

            sources["annotation"],
            sources["duplicates"],
            sources["duplicate_summary"],

            *utilities
        ]

        contract = {
            "research_name": "DSHC",
            "phase": 10,
            "step": "02D",

            "evaluation_sensitivity_runner_implemented": True,
            "synthetic_sensitivity_validated": True,

            "primary_defect_membership_reconciled": True,

            "primary_annotation_subset_expected_records": 1468,

            "membership_used_for_operational_prediction": False,

            "equal_component_bootstrap_replicates": 10000,
            "component_weighting": "INVERSE_COMPONENT_SIZE",

            "fixed_coverage_selection_requirement_weighted": True,

            "weighted_risk_evaluation": True,

            "subset_primary_coverage": 0.8,
            "subset_descriptive_coverage": 0.2,

            "subset_and_influence_estimates_descriptive": True,

            "cost_sensitivity_integrated": True,

            "training_dependent_extensions_pending": [
                "SA05", "SA09", "SA11", "SA12"
            ],

            "exploratory_penalized_A04_pending": True,

            "primary_hypotheses_modified": False,
            "primary_weighting_modified": False,

            "additional_model_training_authorized": False,
            "outer_test_access_authorized": False,
            "formal_hypothesis_testing_authorized": False,

            "source_artifacts": {
                relative(path): sha256(path)
                for path in source_paths
            }
        }

        CONTRACT.write_text(
            json.dumps(contract, indent=2),
            encoding="utf-8"
        )

    print("\n" + "=" * 72)
    print("02D | FINAL SENSITIVITY INTEGRATION SUMMARY")
    print("=" * 72)

    print("Evaluation mode              :", mode.upper())
    print("Evaluation records           :", len(frame))
    print("Subset profiles              :", len(subset_results))
    print("Component influence profiles :", len(influence))
    print("Weighted hypothesis profiles :", len(weighted_results))
    print("Registered sensitivities     :", len(register))
    print("Validation checks            :", len(CHECKS))
    print("Failed validation checks     : 0")

    print("\nEQUAL-COMPONENT INFERENCE")

    print(
        weighted_results[
            [
                "hypothesis",
                "point_estimate",
                "ci95_lower",
                "ci95_upper",
                "valid_replicates"
            ]
        ].to_string(index=False)
    )

    print("\nSENSITIVITY REGISTER")

    print(register.to_string(index=False))

    print("\nRESEARCH STATUS")
    print("Annotation subset evaluation   : INTEGRATED")
    print("Duplicate sensitivity          : INTEGRATED")
    print("Conflict sensitivity           : INTEGRATED")
    print("Equal-component inference      : INTEGRATED")
    print("Component influence evaluation : INTEGRATED")
    print("Supported-label sensitivity    : INTEGRATED")
    print("Backoff and review sensitivity  : INTEGRATED")
    print("Training-dependent extensions  : PENDING DECISION")
    print("Exploratory A04 sensitivity     : PENDING")
    print("Primary specifications         : PRESERVED")

    if not args.execute:

        print("Outer test access              : BLOCKED")
        print("Primary hypotheses H1/H2/H3    : UNTESTED")
        print("Formal hypothesis testing      : BLOCKED")

    print("\n" + "=" * 72)
    print("02D | SENSITIVITY INTEGRATION COMPLETED")
    print("=" * 72)


if __name__ == "__main__":
    main()
