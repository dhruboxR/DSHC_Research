from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import ast

import numpy as np
import pandas as pd


ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"

WORK = ROOT / "experiments/robustness"

OUT = WORK / "outputs"
V = OUT / "validated"
T = OUT / "tables"
P = OUT / "predictions"
M = OUT / "metrics"
R = OUT / "reports"

FREEZE = (
    ROOT / "dataset/preparation/outputs/frozen/DSHC_v1"
)

CHECKS, VERIFIED, SAVED = [], {}, []

CONFIGURATIONS = [
    "B02", "R-B01", "R-B02", "R-B03"
]

MANIFEST = (
    V / "06_robustness_feature_reconciliation_manifest.json"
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


def save_csv(path, data):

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


def verified_file(path):

    relative = str(path.relative_to(ROOT))

    check(
        f"Verified source: {relative}",
        relative in VERIFIED
        and sha256(path) == VERIFIED[relative]
    )

    return path


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 8 | ABLATION AND ROBUSTNESS EVALUATION")
print("06 | ROBUSTNESS FEATURE RECONCILIATION")
print("=" * 72)

check(
    "Feature reconciliation not previously completed",
    not MANIFEST.exists()
)


# ============================================================
# 1. INHERITED ARTIFACT VERIFICATION
# ============================================================

directories = [
    ROOT / "experiments/baselines/outputs/validated",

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
    V / "05_robustness_hierarchical_loss_manifest.json"
)

check(
    "Robustness loss evaluation completed",

    previous[
        "robustness_loss_evaluation_completed"
    ]

    and previous[
        "original_B02_losses_reproduced"
    ]
)

release_path = (
    FREEZE / "DSHC_v1_release_manifest.json"
)

release = read_json(release_path)
release_hash = sha256(release_path)

check(
    "Frozen release preserved",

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
        f"Frozen artifact integrity: {relative}",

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
# 2. RECOVER CLASSIFICATION TARGETS
# ============================================================

taxonomy = read_json(
    frozen_file(
        "03_hierarchical_taxonomy.json"
    )
)

CHILD_TARGETS = taxonomy[
    "child_target_columns"
]

check(
    "Forty frozen child dimensions",
    len(CHILD_TARGETS) == 40
)

predictions = pd.read_csv(
    verified_file(
        P / "03E_traditional_robustness_oof_predictions.csv"
    ),

    dtype={"requirementID": str}
)

gold = pd.read_csv(
    verified_file(
        M / "03E_traditional_robustness_oof_gold.csv"
    ),

    dtype={"requirementID": str}
)

reference = pd.read_csv(
    verified_file(
        T / "03E_outer_development_profiles.csv"
    )
)

keys = [
    "outer_fold",
    "crossfit_fold",
    "requirementID"
]

gold_columns = [
    f"gold__{target}"
    for target in CHILD_TARGETS
]

prediction_columns = [
    f"pred__{target}"
    for target in CHILD_TARGETS
]

probability_columns = [
    f"prob__{target}"
    for target in CHILD_TARGETS
]

check(
    "Development populations preserved",
    len(predictions) == 10292
    and len(gold) == 2573
)

check(
    "Unique supervision records",
    not gold.duplicated(keys).any()
)

check(
    "Unique prediction records",

    not predictions.duplicated(
        keys + ["configuration"]
    ).any()
)

check(
    "Gold operational columns absent",

    not any(
        column.startswith("gold__")
        for column in predictions.columns
    )
)

check(
    "Original primary integration remains blocked",

    not predictions[
        "primary_integration_eligible"
    ].any()
)

check(
    "Four registered robustness configurations",

    set(predictions["configuration"])
    == set(CONFIGURATIONS)
)

check(
    "Binary gold classification targets",

    np.isin(
        gold[gold_columns].to_numpy(),
        [0, 1]
    ).all()
)

check(
    "Binary child predictions",

    np.isin(
        predictions[prediction_columns].to_numpy(),
        [0, 1]
    ).all()
)

probabilities = predictions[
    probability_columns
].to_numpy(dtype=float)

check(
    "Threshold-aware child decisions reproduced",

    np.array_equal(
        predictions[
            prediction_columns
        ].to_numpy(dtype=int),

        (
            probabilities

            >= predictions[
                "threshold"
            ].to_numpy(dtype=float)[:, None]

        ).astype(int)
    )
)


# ============================================================
# 3. CONSTRUCT UPDATED ERROR SUPERVISION
# ============================================================

aligned = predictions.merge(
    gold[keys + gold_columns],

    on=keys,

    how="left",

    validate="many_to_one"
)

check(
    "All supervision rows aligned",

    len(aligned) == 10292

    and not aligned[
        gold_columns
    ].isna().any().any()
)

y = aligned[
    gold_columns
].to_numpy(dtype=int)

p = aligned[
    prediction_columns
].to_numpy(dtype=int)

error_targets = aligned[
    keys + [
        "configuration",
        "threshold"
    ]
].copy()

error_targets["child_exact_set_error"] = (
    y != p
).any(axis=1).astype(int)

error_targets["supervision_only"] = True

error_targets[
    "operational_feature_eligible"
] = False

error_targets[
    "training_authorized"
] = False

profiles = []

for (configuration, outer), frame in (
    error_targets.groupby(
        ["configuration", "outer_fold"]
    )
):

    errors = int(
        frame["child_exact_set_error"].sum()
    )

    records = len(frame)

    expected = reference.loc[
        reference["configuration"].eq(configuration)

        & reference["outer_fold"].eq(outer)
    ]

    check(
        "Unique classification reference profile",
        len(expected) == 1
    )

    expected = expected.iloc[0]

    check(
        "Classification error targets reproduced",

        abs(
            errors / records

            - expected[
                "child_exact_set_error_rate"
            ]

        ) <= 1e-12
    )

    profiles.append({
        "configuration": configuration,
        "outer_fold": int(outer),

        "records": records,

        "classification_errors": errors,

        "correct_classifications": records - errors,

        "error_rate": errors / records
    })

profiles = pd.DataFrame(profiles)

original = profiles.loc[
    profiles["configuration"].eq("B02")
]

check(
    "Original B02 classification errors reproduced",

    original["classification_errors"].sum()
    == 2191
)

check(
    "Original B02 correct classifications reproduced",

    original["correct_classifications"].sum()
    == 382
)

check(
    "Complete robustness error supervision",
    len(error_targets) == 10292
)


# ============================================================
# 4. AUDIT ORIGINAL FEATURE IMPLEMENTATION
# ============================================================

source_roots = [
    ROOT / "experiments/baselines/scripts",
    ROOT / "experiments/error_prediction/scripts"
]

source_rows = []
threshold_sites = []

for directory in source_roots:

    for path in sorted(
        directory.glob("*.py")
    ):

        source = path.read_text()

        lower_source = source.lower()

        relevant = (
            "e03" in lower_source

            or "e04" in lower_source

            or "uncertainty" in lower_source

            or "entropy" in lower_source

            or (
                "feature" in lower_source
                and "threshold" in lower_source
            )
        )

        if not relevant:
            continue

        tree = ast.parse(source)

        relative = str(
            path.relative_to(ROOT)
        )

        functions = [
            node.name

            for node in ast.walk(tree)

            if isinstance(
                node,
                ast.FunctionDef
            )

            and any(
                term in node.name.lower()

                for term in [
                    "feature",
                    "uncertainty",
                    "entropy",
                    "margin",
                    "confidence",
                    "threshold",
                    "hierarchy"
                ]
            )
        ]

        source_rows.append({
            "source": relative,

            "sha256": sha256(path),

            "registered_artifact":
                relative in VERIFIED,

            "contains_E03":
                "e03" in lower_source,

            "contains_E04":
                "e04" in lower_source,

            "relevant_functions":
                "; ".join(functions)
        })

        for line_number, line in enumerate(
            source.splitlines(),
            start=1
        ):

            if (
                "0.5" in line

                or "threshold" in line.lower()
            ):

                threshold_sites.append({
                    "source": relative,

                    "line_number": line_number,

                    "source_line": line.strip()
                })

source_audit = pd.DataFrame(source_rows)

threshold_audit = pd.DataFrame(
    threshold_sites
)

check(
    "Original feature implementation sources located",
    not source_audit.empty
)


# ============================================================
# 5. DISCOVER VERIFIED CANONICAL FEATURE SCHEMAS
# ============================================================

schema_rows = []
column_rows = []

for relative, expected in sorted(
    VERIFIED.items()
):

    path = ROOT / relative

    if path.suffix.lower() != ".csv":
        continue

    if not (
        relative.startswith(
            "experiments/baselines/"
        )

        or relative.startswith(
            "experiments/error_prediction/"
        )
    ):
        continue

    name = path.name.lower()

    relevant = (
        "e03" in name

        or "e04" in name

        or "feature" in name

        or "feature" in str(path.parent).lower()
    )

    if not relevant:
        continue

    header = pd.read_csv(
        path,
        nrows=0
    ).columns.tolist()

    # Locate possible canonical feature matrices.
    # Do not assume that metadata columns are features.

    if not 150 <= len(header) <= 180:
        continue

    schema_rows.append({
        "source": relative,

        "total_columns": len(header),

        "sha256": expected
    })

    for position, column in enumerate(header):

        column_rows.append({
            "source": relative,

            "position": position,

            "column": column
        })

schema_audit = pd.DataFrame(
    schema_rows,

    columns=[
        "source",
        "total_columns",
        "sha256"
    ]
)

schema_columns = pd.DataFrame(
    column_rows,

    columns=[
        "source",
        "position",
        "column"
    ]
)

print("\nCANDIDATE CANONICAL FEATURE MATRICES")

if not schema_audit.empty:

    print(
        schema_audit[
            [
                "source",
                "total_columns"
            ]
        ].to_string(index=False)
    )

else:

    print(
        "No candidate matrices identified "
        "by the schema discovery filter."
    )


# ============================================================
# 6. FEATURE RECONSTRUCTION REQUIREMENTS
# ============================================================

requirements = [
    {
        "requirement_id": "RF01",

        "feature_group": "Probability features",

        "required_operation":
            "Recompute from current classifier probabilities",

        "status": "PENDING"
    },

    {
        "requirement_id": "RF02",

        "feature_group": "Decision-dependent features",

        "required_operation":
            "Use the current crossfit-specific threshold "
            "and actual binary predictions",

        "status": "PENDING"
    },

    {
        "requirement_id": "RF03",

        "feature_group": "Training support features",

        "required_operation":
            "Use matched training-only prevalence and "
            "trainability indicators",

        "status": "PENDING"
    },

    {
        "requirement_id": "RF04",

        "feature_group": "Linguistic features",

        "required_operation":
            "Reuse verified annotation-free linguistic inputs",

        "status": "PENDING"
    },

    {
        "requirement_id": "RF05",

        "feature_group": "Defect probability",

        "required_operation":
            "Reuse matched D02 non-conformance predictions",

        "status": "PENDING"
    },

    {
        "requirement_id": "RF06",

        "feature_group": "Error supervision",

        "required_operation":
            "Reconstruct child exact-set error for "
            "each robustness configuration",

        "status": "COMPLETED"
    },

    {
        "requirement_id": "RF07",

        "feature_group": "Matched estimator comparison",

        "required_operation":
            "E04 adds exactly one predicted defect feature "
            "to the matched E03 feature matrix",

        "status": "PENDING"
    },

    {
        "requirement_id": "RF08",

        "feature_group": "Numerical reproduction",

        "required_operation":
            "Reproduce original B02 E03/E04 matrices "
            "before accepting robustness reconstruction",

        "status": "PENDING"
    },

    {
        "requirement_id": "RF09",

        "feature_group": "Evaluation isolation",

        "required_operation":
            "No fitted-score evaluation presented as independent; "
            "no reserved evaluation access",

        "status": "REQUIRED"
    }
]

requirements = pd.DataFrame(
    requirements
)


# ============================================================
# 7. SAVE AUDIT AND SUPERVISION
# ============================================================

save_csv(
    M / "06_robustness_error_supervision.csv",
    error_targets
)

save_csv(
    T / "06_robustness_error_profiles.csv",
    profiles
)

save_csv(
    T / "06_feature_implementation_source_audit.csv",
    source_audit
)

save_csv(
    T / "06_threshold_dependent_source_sites.csv",
    threshold_audit
)

save_csv(
    T / "06_canonical_feature_schema_candidates.csv",
    schema_audit
)

save_csv(
    T / "06_canonical_feature_schema_columns.csv",
    schema_columns
)

save_csv(
    T / "06_feature_reconstruction_requirements.csv",
    requirements
)


# ============================================================
# 8. ARTIFACT PRESERVATION
# ============================================================

for relative, expected in VERIFIED.items():

    check(
        f"Inherited preservation: {relative}",
        sha256(ROOT / relative) == expected
    )

for relative, expected in inventory.items():

    check(
        f"Frozen preservation: {relative}",
        sha256(FREEZE / relative) == expected
    )

check(
    "Frozen manifest preserved",
    sha256(release_path) == release_hash
)

for row in source_audit.itertuples(
    index=False
):

    check(
        "Inspected source preserved",

        sha256(ROOT / row.source)
        == row.sha256
    )

save_csv(
    T / "06_feature_reconciliation_validation_checks.csv",
    CHECKS
)

summary = (
    profiles.groupby("configuration")
    .agg(
        records=("records", "sum"),

        classification_errors=(
            "classification_errors",
            "sum"
        ),

        correct_classifications=(
            "correct_classifications",
            "sum"
        ),

        mean_fold_error_rate=(
            "error_rate",
            "mean"
        )
    )
    .reset_index()
)

save_csv(
    T / "06_robustness_error_summary.csv",
    summary
)


# ============================================================
# 9. FINAL SUMMARY
# ============================================================

report = f"""
========================================================================
06 | FINAL ROBUSTNESS FEATURE RECONCILIATION SUMMARY
========================================================================
Inherited artifacts verified : {len(VERIFIED)}
Frozen artifacts verified    : 422
Classifier configurations    : 4
Error supervision rows       : {len(error_targets)}
Configuration-fold profiles  : {len(profiles)}
Feature sources audited      : {len(source_audit)}
Threshold-related sites      : {len(threshold_audit)}
Canonical schema candidates  : {len(schema_audit)}
Reconstruction requirements  : {len(requirements)}
Validation checks            : {len(CHECKS)}
Failed validation checks     : 0

ROBUSTNESS ERROR SUPERVISION
{summary.round(5).to_string(index=False)}

RESEARCH STATUS
Error supervision             : RECONSTRUCTED
Original B02 error targets    : REPRODUCED
Feature implementation audit  : COMPLETED
Threshold-dependent features  : IDENTIFICATION STARTED
Canonical feature reproduction: PENDING
D02 alignment                 : PENDING
Robustness feature matrices   : NOT CONSTRUCTED
Error estimator training      : BLOCKED
Action-risk training          : BLOCKED
Primary classifier            : B02 PRESERVED
Primary hypotheses H1/H2/H3    : UNTESTED
Formal hypothesis testing     : BLOCKED
Reserved calibration access   : BLOCKED
Outer test access              : BLOCKED
Frozen artifacts modified      : NO
"""

report_path = (
    R / "06_robustness_feature_reconciliation_report.txt"
)

report_path.write_text(
    report,
    encoding="utf-8"
)

SAVED.append(report_path)

save_json(
    MANIFEST,
    {
        "research_name": "DSHC",

        "phase": 8,

        "script": "06",

        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "all_validation_checks_passed": True,

        "feature_implementation_audit_completed": True,

        "error_supervision_reconstructed": True,

        "original_B02_error_targets_reproduced": True,

        "canonical_feature_reproduction_completed": False,

        "robustness_feature_matrices_constructed": False,

        "downstream_training_authorized": False,

        "frozen_release_manifest_sha256":
            release_hash,

        "frozen_artifacts_verified": 422,

        "verified_inherited_artifacts":
            len(VERIFIED),

        "error_supervision_rows": len(
            error_targets
        ),

        "feature_sources_audited":
            len(source_audit),

        "validation_checks": len(CHECKS),

        "additional_model_training_performed": False,

        "formal_hypothesis_testing_performed": False,

        "reserved_calibration_accessed": False,

        "outer_test_accessed": False,

        "frozen_artifacts_modified": False,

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
print("06 | FEATURE RECONCILIATION AUDIT COMPLETED")
print("=" * 72)
