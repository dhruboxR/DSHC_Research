from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import sys
import importlib.util

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"

BASE = ROOT / "experiments/baselines"
WORK = ROOT / "experiments/robustness"

OUT = WORK / "outputs"
V = OUT / "validated"
T = OUT / "tables"
P = OUT / "predictions"
R = OUT / "reports"
FEATURES = OUT / "features"

FREEZE = (
    ROOT / "dataset/preparation/outputs/frozen/DSHC_v1"
)

CHECKS, VERIFIED, SAVED = [], {}, []

CONFIGURATIONS = [
    "B02", "R-B01", "R-B02", "R-B03"
]

METADATA = [
    "requirementID",
    "projectID",
    "leakage_group",
    "outer_fold",
    "crossfit_fold"
]

MANIFEST = (
    V / "06A_threshold_aware_features_manifest.json"
)


def check(name, condition):

    passed = bool(condition)

    CHECKS.append({
        "check": name,
        "status": "PASS" if passed else "FAIL"
    })

    if not passed:
        raise RuntimeError(name)


def sha256(path):

    h = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(1048576),
            b""
        ):
            h.update(block)

    return h.hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def verified_file(path):

    relative = str(path.relative_to(ROOT))

    check(
        f"Verified source: {relative}",
        relative in VERIFIED
        and sha256(path) == VERIFIED[relative]
    )

    return path


def read_csv(path):

    return pd.read_csv(
        verified_file(path),

        dtype={
            "requirementID": str,
            "projectID": str,
            "leakage_group": str
        }
    )


def save_csv(path, data):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    pd.DataFrame(data).to_csv(
        path,
        index=False
    )

    SAVED.append(path)


def save_json(path, data):

    path.write_text(
        json.dumps(
            data,
            indent=2,
            allow_nan=False
        )
    )

    SAVED.append(path)


def load_module(name, path):

    spec = importlib.util.spec_from_file_location(
        name,
        verified_file(path)
    )

    module = importlib.util.module_from_spec(
        spec
    )

    spec.loader.exec_module(module)

    return module


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 8 | ABLATION AND ROBUSTNESS EVALUATION")
print("06A | THRESHOLD-AWARE FEATURE RECONSTRUCTION")
print("=" * 72)

check(
    "Feature reconstruction not previously completed",
    not MANIFEST.exists()
)


# ============================================================
# 1. INHERITED ARTIFACT VERIFICATION
# ============================================================

directories = [
    BASE / "outputs/validated",

    ROOT / (
        "experiments/defect_error_association/"
        "outputs/validated"
    ),

    ROOT / (
        "experiments/error_prediction/"
        "outputs/validated"
    ),

    ROOT / (
        "experiments/selective_classification/"
        "outputs/validated"
    ),

    V
]

for directory in directories:

    for path in sorted(
        directory.glob("*manifest.json")
    ):

        manifest = read_json(path)

        if "exported_artifacts" not in manifest:
            continue

        check(
            f"Inherited validation: {path.name}",

            manifest.get(
                "all_validation_checks_passed",

                manifest.get(
                    "validation_passed",
                    False
                )
            ) is True
        )

        exported = manifest["exported_artifacts"]

        entries = (
            exported.items()

            if isinstance(exported, dict)

            else [
                (
                    item["path"],
                    item["sha256"]
                )
                for item in exported
            ]
        )

        for relative, expected in entries:

            artifact = (ROOT / relative).resolve()

            check(
                f"Artifact integrity: {relative}",

                artifact.is_relative_to(
                    ROOT.resolve()
                )

                and artifact.is_file()

                and sha256(artifact) == expected
            )

            if relative in VERIFIED:

                check(
                    "Consistent inherited checksum",
                    VERIFIED[relative] == expected
                )

            VERIFIED[relative] = expected


previous = read_json(
    V / "06_robustness_feature_reconciliation_manifest.json"
)

check(
    "Previous feature audit completed",

    previous[
        "feature_implementation_audit_completed"
    ]

    and previous[
        "error_supervision_reconstructed"
    ]
)

release_path = (
    FREEZE / "DSHC_v1_release_manifest.json"
)

release = read_json(release_path)
release_hash = sha256(release_path)

check(
    "Frozen release unchanged",

    release_hash
    == previous[
        "frozen_release_manifest_sha256"
    ]
)

inventory = {
    item["path"]: item["sha256"]
    for item in release["artifacts"]
}

check(
    "Frozen inventory count",
    len(inventory) == 422
)

for relative, expected in inventory.items():

    path = (FREEZE / relative).resolve()

    check(
        f"Frozen integrity: {relative}",

        path.is_relative_to(FREEZE.resolve())

        and path.is_file()

        and sha256(path) == expected
    )


def frozen_file(name):

    matches = [
        relative
        for relative in inventory
        if Path(relative).name == name
    ]

    check(
        f"Unique frozen artifact: {name}",
        len(matches) == 1
    )

    return FREEZE / matches[0]


# ============================================================
# 2. RECOVER VERIFIED FEATURE UTILITIES
# ============================================================

operational = load_module(
    "dshc_robustness_operational_features",

    BASE / "scripts/dshc_operational_features.py"
)

canonical = load_module(
    "dshc_robustness_canonical_features",

    BASE / "scripts/dshc_canonical_features.py"
)

check(
    "Original feature threshold",
    operational.THRESHOLD == 0.5
)

verified_file(
    BASE / "scripts/dshc_dataset_loader.py"
)

sys.path.insert(
    0,
    str(BASE / "scripts")
)

from dshc_dataset_loader import FrozenDatasetLoader

loader = FrozenDatasetLoader()

taxonomy = read_json(
    frozen_file(
        "03_hierarchical_taxonomy.json"
    )
)

TARGETS = (
    taxonomy["parent_target_columns"]

    + taxonomy["child_target_columns"]
)

check(
    "Original taxonomy dimensions",
    len(TARGETS) == 49
)


# Adapt the existing feature utility in memory.
# No inherited source code is modified.

def build_threshold_features(
    probabilities,
    trainable,
    prevalence,
    linguistic,
    defects,
    linguistic_names,
    threshold
):

    check(
        "Valid registered classification threshold",
        0 < threshold < 1
    )

    previous_threshold = (
        operational.THRESHOLD
    )

    try:

        operational.THRESHOLD = float(
            threshold
        )

        result = operational.build_features(
            probabilities=probabilities,

            trainable=trainable,

            prevalence=prevalence,

            linguistic=linguistic,

            defect_probability=defects,

            target_names=TARGETS,

            linguistic_names=linguistic_names
        )

    finally:

        operational.THRESHOLD = (
            previous_threshold
        )

    return result


# ============================================================
# 3. THRESHOLD-SPECIFIC SYNTHETIC VALIDATION
# ============================================================

original_threshold = operational.THRESHOLD

try:

    operational.THRESHOLD = 0.2

    structure = operational.prediction_structure(
        np.array([0.1, 0.3, 0.4]),

        np.array([0.1, 0.3, 0.4])
    )

    check(
        "Threshold-aware predicted cardinality",
        structure["predicted_cardinality"] == 2
    )

    summary = operational.uncertainty_summary(
        np.array([0.1, 0.3]),

        np.array([True, True])
    )

    check(
        "Threshold-aware boundary distance",

        abs(
            summary["mean_boundary_distance"]
            - 0.1
        ) <= 1e-12
    )

finally:

    operational.THRESHOLD = original_threshold

check(
    "Original global threshold restored",
    operational.THRESHOLD == 0.5
)


# ============================================================
# 4. LOAD ROBUSTNESS OPERATIONAL INPUTS
# ============================================================

predictions = read_csv(
    P / "03E_traditional_robustness_oof_predictions.csv"
)

registered_thresholds = read_csv(
    T / "03E_selected_thresholds.csv"
)

check(
    "Complete robustness operational population",
    len(predictions) == 10292
)

check(
    "Gold fields excluded from operational predictions",

    not any(
        column.startswith("gold__")
        for column in predictions.columns
    )
)

check(
    "Existing isolation preserved",

    not predictions[
        "primary_integration_eligible"
    ].any()

    and not predictions[
        "confirmatory_evaluation_eligible"
    ].any()
)

probability_columns = [
    f"prob__{target}"
    for target in TARGETS
]

support_columns = [
    f"trainable__{target}"
    for target in TARGETS
]

prevalence_columns = [
    f"prevalence__{target}"
    for target in TARGETS
]

decision_columns = [
    f"pred__{target}"
    for target in TARGETS
]

check(
    "All operational classification dimensions available",

    set(
        probability_columns

        + support_columns

        + prevalence_columns

        + decision_columns
    )

    <= set(predictions.columns)
)

pending_outputs = []
profile_rows = []
reproduction_rows = []
defect_alignment_rows = []


# ============================================================
# 5. RECONSTRUCT FEATURES BY OUTER FOLD
# ============================================================

for outer in [1, 2, 3]:

    original_e03 = read_csv(
        BASE / (
            f"outputs/canonical_features/fold_{outer}/"
            "13A_E03_features.csv"
        )
    )

    original_e04 = read_csv(
        BASE / (
            f"outputs/canonical_features/fold_{outer}/"
            "13A_E04_features.csv"
        )
    )

    raw_e03 = verified_file(
        BASE / (
            f"outputs/features/fold_{outer}/"
            "11_E03_development_features.csv"
        )
    )

    raw_columns = pd.read_csv(
        raw_e03,
        nrows=0
    ).columns.tolist()

    linguistic_names = [
        column.removeprefix("text__")

        for column in raw_columns

        if column.startswith("text__")
    ]

    expected_e03 = [
        column

        for column in original_e03.columns

        if column not in METADATA
    ]

    expected_e04 = [
        column

        for column in original_e04.columns

        if column not in METADATA
    ]

    check(
        "Original canonical feature dimensions",

        len(expected_e03) == 155

        and len(expected_e04) == 156

        and len(linguistic_names) == 29
    )

    check(
        "Canonical E04 adds exactly one defect feature",

        expected_e04

        == expected_e03 + [
            "predicted_non_conformance_probability"
        ]
    )

    check(
        "Original canonical identifiers unique",

        original_e03["requirementID"].is_unique

        and original_e04[
            "requirementID"
        ].is_unique
    )

    operational_reference = read_csv(
        BASE / (
            f"outputs/predictions/integrated/fold_{outer}/"
            "06_traditional_operational_predictions.csv"
        )
    )

    check(
        "Original D02 operational probability available",

        "D02__prob__non_conformance"

        in operational_reference.columns
    )

    check(
        "Unique original operational identifiers",

        operational_reference[
            "requirementID"
        ].is_unique
    )

    canonical_reference = {
        "E03": original_e03,
        "E04": original_e04
    }

    expected_features = {
        "E03": expected_e03,
        "E04": expected_e04
    }

    fold_frames = {
        (config, estimator): []

        for config in CONFIGURATIONS

        for estimator in ["E03", "E04"]
    }

    for crossfit in [1, 2, 3]:

        holdout = loader.load(
            outer_fold=outer,

            stage="crossfit",

            role="crossfit_holdout",

            population="primary",

            task="classification",

            crossfit_fold=crossfit
        )

        check(
            "No fitting access requested",
            not holdout.fit_allowed
        )

        auxiliary = pd.concat(
            [
                holdout.metadata[
                    [
                        "requirementID",
                        "projectID",
                        "leakage_group"
                    ]
                ].reset_index(drop=True),

                holdout.linguistic_features[
                    linguistic_names
                ].reset_index(drop=True)
            ],

            axis=1
        )

        auxiliary["requirementID"] = (
            auxiliary[
                "requirementID"
            ].astype(str)
        )

        auxiliary = auxiliary.set_index(
            "requirementID"
        )

        check(
            "Unique linguistic identifiers",
            auxiliary.index.is_unique
        )

        defect_reference = operational_reference.loc[
            operational_reference[
                "crossfit_fold"
            ].eq(crossfit)
        ].set_index(
            "requirementID"
        )

        check(
            "Original D02 population matches holdout",

            set(defect_reference.index)

            == set(auxiliary.index)
        )

        for configuration in CONFIGURATIONS:

            subset = predictions.loc[
                predictions[
                    "configuration"
                ].eq(configuration)

                & predictions[
                    "outer_fold"
                ].eq(outer)

                & predictions[
                    "crossfit_fold"
                ].eq(crossfit)
            ].copy()

            check(
                "Complete matched feature population",

                len(subset) == holdout.size

                and subset[
                    "requirementID"
                ].is_unique

                and set(
                    subset["requirementID"]
                ) == set(auxiliary.index)
            )

            ids = subset[
                "requirementID"
            ].tolist()

            x = auxiliary.loc[
                ids,
                linguistic_names
            ].to_numpy(dtype=float)

            matched_defects = defect_reference.loc[
                ids
            ]

            defects = matched_defects[
                "D02__prob__non_conformance"
            ].to_numpy(dtype=float)

            for column in [
                "projectID",
                "leakage_group"
            ]:

                check(
                    f"Linguistic metadata aligned: {column}",

                    subset[column].astype(str).tolist()

                    == auxiliary.loc[
                        ids,
                        column
                    ].astype(str).tolist()
                )

                check(
                    f"D02 metadata aligned: {column}",

                    subset[column].astype(str).tolist()

                    == matched_defects[
                        column
                    ].astype(str).tolist()
                )

            check(
                "Valid matched D02 probabilities",

                np.isfinite(defects).all()

                and (
                    (defects >= 0)

                    & (defects <= 1)
                ).all()
            )

            thresholds = subset[
                "threshold"
            ].unique()

            check(
                "One registered threshold per crossfit",
                len(thresholds) == 1
            )

            threshold = float(
                thresholds[0]
            )

            if configuration in [
                "B02", "R-B01"
            ]:

                check(
                    "Fixed threshold preserved",
                    threshold == 0.5
                )

            else:

                weighting = (
                    "UNWEIGHTED"

                    if configuration == "R-B02"

                    else "BALANCED"
                )

                choice = registered_thresholds.loc[
                    registered_thresholds[
                        "outer_fold"
                    ].eq(outer)

                    & registered_thresholds[
                        "crossfit_fold"
                    ].eq(crossfit)

                    & registered_thresholds[
                        "weighting"
                    ].eq(weighting)
                ]

                check(
                    "Nested selected threshold reproduced",

                    len(choice) == 1

                    and abs(
                        threshold

                        - float(
                            choice.iloc[0][
                                "selected_threshold"
                            ]
                        )

                    ) <= 1e-12
                )

            p = subset[
                probability_columns
            ].to_numpy(dtype=float)

            mask = subset[
                support_columns
            ].to_numpy(dtype=int)

            prevalence = subset[
                prevalence_columns
            ].to_numpy(dtype=float)

            decisions = subset[
                decision_columns
            ].to_numpy(dtype=int)

            check(
                "Threshold-aware decisions reproduced",

                np.array_equal(
                    decisions,

                    (p >= threshold).astype(int)
                )
            )

            original_support = matched_defects[
                [
                    f"B02__trainable__{target}"
                    for target in TARGETS
                ]
            ].to_numpy(dtype=int)

            original_prevalence = matched_defects[
                [
                    f"B02__prevalence__{target}"
                    for target in TARGETS
                ]
            ].to_numpy(dtype=float)

            check(
                "Training support unchanged",
                np.array_equal(
                    mask,
                    original_support
                )
            )

            check(
                "Training prevalence unchanged",

                np.allclose(
                    prevalence,

                    original_prevalence,

                    atol=1e-12,
                    rtol=0
                )
            )

            built = build_threshold_features(
                probabilities=p,

                trainable=mask,

                prevalence=prevalence,

                linguistic=x,

                defects=defects,

                linguistic_names=linguistic_names,

                threshold=threshold
            )

            check(
                "Shared raw E03/E04 features identical",

                built["E03"].equals(
                    built["E04"][
                        built["E03"].columns
                    ]
                )
            )

            converted = {}

            for estimator in ["E03", "E04"]:

                features = canonical.canonicalize(
                    built[estimator],

                    expected_features[estimator]
                )

                check(
                    f"{estimator}: expected dimensions",

                    features.shape == (
                        len(subset),

                        155

                        if estimator == "E03"

                        else 156
                    )
                )

                check(
                    "Finite reconstructed feature values",

                    np.isfinite(
                        features.to_numpy(
                            dtype=float
                        )
                    ).all()
                )

                converted[estimator] = features

            check(
                "Canonical matched E03/E04 identity",

                converted["E03"].equals(
                    converted["E04"][
                        expected_e03
                    ]
                )
            )

            check(
                "D02 feature numerically preserved",

                np.array_equal(
                    converted["E04"][
                        "predicted_non_conformance_probability"
                    ].to_numpy(dtype=float),

                    defects
                )
            )


            # Validate threshold-dependent features directly
            # against the actual binary decisions.

            for level, indices in [
                ("parent", slice(0, 9)),
                ("child", slice(9, 49))
            ]:

                expected_cardinality = (
                    decisions[:, indices]
                    .sum(axis=1)
                )

                check(
                    f"{level} cardinality reproduced",

                    np.array_equal(
                        converted["E03"][
                            f"{level}_predicted_cardinality"
                        ],

                        expected_cardinality
                    )
                )

                check(
                    f"{level} empty prediction reproduced",

                    np.array_equal(
                        converted["E03"][
                            f"{level}_empty_prediction"
                        ],

                        (
                            expected_cardinality == 0
                        ).astype(int)
                    )
                )

                active = mask[
                    :, indices
                ].astype(bool)

                distance = np.abs(
                    p[:, indices]
                    - threshold
                )

                active_count = active.sum(
                    axis=1
                )

                expected_distance = np.divide(
                    (distance * active).sum(axis=1),

                    active_count,

                    out=np.zeros(
                        len(subset),
                        dtype=float
                    ),

                    where=active_count > 0
                )

                check(
                    f"{level} boundary distance reproduced",

                    np.allclose(
                        converted["E03"][
                            f"{level}_mean_boundary_distance"
                        ],

                        expected_distance,

                        atol=1e-12,

                        rtol=0
                    )
                )

            defect_alignment_rows.append({
                "configuration": configuration,

                "outer_fold": outer,

                "crossfit_fold": crossfit,

                "records": len(subset),

                "D02_alignment": "PASS"
            })

            for estimator in ["E03", "E04"]:

                combined = pd.concat(
                    [
                        subset[
                            METADATA
                        ].reset_index(drop=True),

                        converted[
                            estimator
                        ].reset_index(drop=True)
                    ],

                    axis=1
                )

                combined = combined[
                    canonical_reference[
                        estimator
                    ].columns
                ]

                fold_frames[
                    (
                        configuration,
                        estimator
                    )
                ].append(combined)


    # ========================================================
    # 6. EXACT ORIGINAL B02 FEATURE REPRODUCTION
    # ========================================================

    for (
        configuration,
        estimator
    ), frames in fold_frames.items():

        matrix = pd.concat(
            frames,
            ignore_index=True
        )

        reference = canonical_reference[
            estimator
        ]

        check(
            "Complete fold feature population",

            len(matrix) == len(reference)

            and matrix[
                "requirementID"
            ].is_unique

            and set(
                matrix["requirementID"]
            ) == set(
                reference["requirementID"]
            )
        )

        matrix = (
            matrix.set_index("requirementID")

            .loc[
                reference["requirementID"]
            ]

            .reset_index()
        )

        matrix = matrix[
            reference.columns
        ]

        for column in METADATA:

            check(
                f"Canonical metadata reproduced: {column}",

                matrix[column].astype(str).tolist()

                == reference[
                    column
                ].astype(str).tolist()
            )

        columns = expected_features[
            estimator
        ]

        if configuration == "B02":

            observed = matrix[
                columns
            ].to_numpy(dtype=float)

            expected = reference[
                columns
            ].to_numpy(dtype=float)

            difference = float(
                np.abs(
                    observed - expected
                ).max()
            )

            if not np.allclose(
                observed,

                expected,

                atol=1e-10,

                rtol=0
            ):

                diagnostics = np.abs(
                    observed - expected
                ).max(axis=0)

                print(
                    pd.DataFrame({
                        "feature": columns,

                        "maximum_difference":
                            diagnostics
                    })

                    .sort_values(
                        "maximum_difference",

                        ascending=False
                    )

                    .head(10)

                    .to_string(index=False)
                )

            check(
                f"Original canonical B02/{estimator} reproduced",

                difference <= 1e-10
            )

            reproduction_rows.append({
                "outer_fold": outer,

                "estimator": estimator,

                "records": len(matrix),

                "feature_dimensions": len(columns),

                "maximum_absolute_difference":
                    difference,

                "reproduced": True
            })

        path = (
            FEATURES

            / f"fold_{outer}"

            / configuration

            / f"06A_{estimator}_features.csv"
        )

        pending_outputs.append(
            (path, matrix)
        )

        profile_rows.append({
            "configuration": configuration,

            "outer_fold": outer,

            "estimator": estimator,

            "records": len(matrix),

            "feature_dimensions": len(columns),

            "constant_features": int(
                (
                    matrix[columns]
                    .nunique() == 1
                ).sum()
            ),

            "missing_values": int(
                matrix[columns]
                .isna().sum().sum()
            ),

            "source_role":
                "EXPLORATORY_ROBUSTNESS_FEATURES",

            "primary_integration_eligible": False,

            "training_authorized": False,

            "source": str(
                path.relative_to(ROOT)
            )
        })

    print(
        f"Outer fold {outer}"
        " | E03/E04 configurations reconstructed"
        " | Original B02 reproduction PASS"
    )


# ============================================================
# 7. COMPLETE FEATURE MATRIX VALIDATION
# ============================================================

profiles = pd.DataFrame(
    profile_rows
)

reproduction = pd.DataFrame(
    reproduction_rows
)

defect_alignment = pd.DataFrame(
    defect_alignment_rows
)

check(
    "Twenty-four complete feature matrices",
    len(pending_outputs) == 24
)

check(
    "Six original B02 canonical matrices reproduced",

    len(reproduction) == 6

    and reproduction["reproduced"].all()
)

check(
    "Complete matched D02 alignment",

    len(defect_alignment) == 36

    and defect_alignment["records"].sum()
    == 10292
)

check(
    "All feature records preserved",

    profiles["records"].sum()
    == 20584
)

check(
    "No missing feature values",

    profiles["missing_values"].sum() == 0
)

check(
    "Original feature utility threshold restored",

    operational.THRESHOLD == 0.5
)

matrices = {
    path: frame
    for path, frame in pending_outputs
}

for outer in [1, 2, 3]:

    base_e04 = matrices[
        FEATURES

        / f"fold_{outer}"

        / "B02"

        / "06A_E04_features.csv"
    ]

    for configuration in CONFIGURATIONS:

        e03 = matrices[
            FEATURES

            / f"fold_{outer}"

            / configuration

            / "06A_E03_features.csv"
        ]

        e04 = matrices[
            FEATURES

            / f"fold_{outer}"

            / configuration

            / "06A_E04_features.csv"
        ]

        check(
            "Saved matrix shared feature identity",

            e03.equals(
                e04[e03.columns]
            )
        )

        check(
            "D02 invariant across classifier configurations",

            np.array_equal(
                e04[
                    "predicted_non_conformance_probability"
                ],

                base_e04[
                    "predicted_non_conformance_probability"
                ]
            )
        )


# ============================================================
# 8. SAVE RECONSTRUCTED FEATURE MATRICES
# ============================================================

for path, frame in pending_outputs:

    save_csv(path, frame)

save_csv(
    T / "06A_robustness_feature_profiles.csv",
    profiles
)

save_csv(
    T / "06A_B02_feature_reproduction.csv",
    reproduction
)

save_csv(
    T / "06A_D02_alignment_profiles.csv",
    defect_alignment
)

save_json(
    V / "06A_robustness_feature_contract.json",
    {
        "feature_generation_scope":
            "PRIMARY_DEVELOPMENT_ROBUSTNESS_ONLY",

        "classifier_configurations":
            CONFIGURATIONS,

        "E03_dimensions": 155,

        "E04_dimensions": 156,

        "additional_E04_feature":
            "predicted_non_conformance_probability",

        "threshold_policy":
            "CURRENT_MATCHED_CROSSFIT_THRESHOLD",

        "boundary_distance":
            "ABSOLUTE_PROBABILITY_MINUS_THRESHOLD",

        "prediction_structure":
            "CURRENT_THRESHOLD_BINARY_DECISIONS",

        "confidence_definition":
            "ORIGINAL_MAX_P_ONE_MINUS_P",

        "entropy_definition":
            "ORIGINAL_BINARY_ENTROPY",

        "weighted_probabilities_calibration":
            "NOT_ESTABLISHED",

        "gold_operational_inputs": False,

        "original_B02_features_reproduced": True,

        "downstream_training_authorized": False,

        "primary_integration_authorized": False,

        "reserved_evaluation_access_authorized": False
    }
)


# ============================================================
# 9. FINAL ARTIFACT PRESERVATION
# ============================================================

for relative, expected in VERIFIED.items():

    check(
        f"Inherited preservation: {relative}",

        sha256(ROOT / relative)
        == expected
    )

for relative, expected in inventory.items():

    check(
        f"Frozen preservation: {relative}",

        sha256(FREEZE / relative)
        == expected
    )

check(
    "Frozen manifest preserved",

    sha256(release_path)
    == release_hash
)

save_csv(
    T / "06A_feature_reconstruction_validation_checks.csv",
    CHECKS
)

maximum_difference = float(
    reproduction[
        "maximum_absolute_difference"
    ].max()
)

display = (
    profiles.groupby(
        [
            "configuration",
            "estimator"
        ],
        as_index=False
    )
    .agg(
        feature_dimensions=(
            "feature_dimensions",
            "first"
        ),

        records=(
            "records",
            "sum"
        ),

        missing_values=(
            "missing_values",
            "sum"
        )
    )
)

report = f"""
========================================================================
06A | FINAL THRESHOLD-AWARE FEATURE SUMMARY
========================================================================
Inherited artifacts verified : {len(VERIFIED)}
Frozen artifacts verified    : 422
Classifier configurations    : 4
Feature matrices constructed : {len(pending_outputs)}
Original B02 matrices matched: 6/6
Maximum B02 feature difference: {maximum_difference:.3e}
Feature records              : {profiles["records"].sum()}
D02 alignment profiles       : {len(defect_alignment)}
Validation checks            : {len(CHECKS)}
Failed validation checks     : 0

ROBUSTNESS FEATURE PROFILES
{display.to_string(index=False)}

RESEARCH STATUS
Threshold-aware reconstruction: COMPLETED
Canonical B02 reproduction    : PASS
E03/E04 shared features        : IDENTICAL
D02 defect probability         : PRESERVED
Linguistic feature schema      : PRESERVED
Gold operational inputs        : NONE
Missing feature values         : 0
Error estimator training       : PENDING APPROVAL
Action-risk training           : BLOCKED
Independent evaluation         : NOT PERFORMED
Primary classifier             : B02 PRESERVED
Primary hypotheses H1/H2/H3     : UNTESTED
Formal hypothesis testing      : BLOCKED
Reserved calibration access    : BLOCKED
Outer test access               : BLOCKED
Frozen artifacts modified       : NO
"""

report_path = (
    R / "06A_threshold_aware_feature_reconstruction_report.txt"
)

report_path.write_text(report)

SAVED.append(report_path)

save_json(
    MANIFEST,
    {
        "research_name": "DSHC",

        "phase": 8,

        "script": "06A",

        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "all_validation_checks_passed": True,

        "threshold_aware_feature_reconstruction_completed":
            True,

        "original_B02_features_reproduced": True,

        "maximum_B02_feature_difference":
            maximum_difference,

        "D02_alignment_validated": True,

        "feature_matrices_constructed": 24,

        "feature_records": 20584,

        "E03_dimensions": 155,

        "E04_dimensions": 156,

        "frozen_release_manifest_sha256":
            release_hash,

        "frozen_artifacts_verified": 422,

        "verified_inherited_artifacts":
            len(VERIFIED),

        "gold_operational_inputs": False,

        "downstream_training_authorized": False,

        "additional_model_training_performed": False,

        "formal_hypothesis_testing_performed": False,

        "reserved_calibration_accessed": False,

        "outer_test_accessed": False,

        "frozen_artifacts_modified": False,

        "validation_checks": len(CHECKS),

        "exported_artifacts": [
            {
                "path": str(path.relative_to(ROOT)),

                "sha256": sha256(path)
            }

            for path in SAVED
        ]
    }
)

print(report)

print("=" * 72)
print("06A | THRESHOLD-AWARE FEATURE RECONSTRUCTION COMPLETED")
print("=" * 72)

