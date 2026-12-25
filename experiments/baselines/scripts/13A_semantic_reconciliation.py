from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import argparse

import numpy as np
import pandas as pd

ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"
WORK = ROOT / "experiments/baselines"
OUT = WORK / "outputs"

V = OUT / "validated"
T = OUT / "tables"
C = WORK / "configs"

FREEZE = ROOT / "dataset/preparation/outputs/frozen/DSHC_v1"

SAVED = []
CHECKS = []
VERIFIED = {}

parser = argparse.ArgumentParser()
parser.add_argument("--approve-closure", action="store_true")
args = parser.parse_args()


def read_json(path):
    return json.loads(path.read_text())


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False))
    SAVED.append(path)


def save_csv(path, data):
    pd.DataFrame(data).to_csv(path, index=False)
    SAVED.append(path)


def check(name, condition):
    passed = bool(condition)

    CHECKS.append({
        "check": name,
        "status": "PASS" if passed else "FAIL"
    })

    if not passed:
        raise RuntimeError(name)


print("=" * 72)
print("DSHC RESEARCH")
print("13A | SEMANTIC RECONCILIATION AND PHASE 4 CLOSURE")
print("=" * 72)

# 1. Verify inherited artifacts

completed = set()

for path in sorted(V.glob("*manifest.json")):

    if path.name.startswith("13A_"):
        continue

    manifest = read_json(path)

    if "exported_artifacts" not in manifest:
        continue

    check(path.name, manifest["all_validation_checks_passed"])

    completed.add(str(manifest["script"]))

    for artifact in manifest["exported_artifacts"]:

        relative = artifact["path"]
        expected = artifact["sha256"]

        assert sha256(ROOT / relative) == expected

        if relative in VERIFIED:
            assert VERIFIED[relative] == expected

        VERIFIED[relative] = expected

required = {
    f"{i:02d}" for i in range(14)
} | {"08A", "08B", "08C", "08D"}

check("All 18 prerequisite scripts", required <= completed)

release_path = FREEZE / "DSHC_v1_release_manifest.json"
release = read_json(release_path)
release_hash = sha256(release_path)

initial = read_json(
    V / "00_baseline_workspace_initialization_manifest.json"
)

check(
    "Original release manifest",
    release_hash == initial["frozen_release_manifest_sha256"]
)

for artifact in release["artifacts"]:
    assert sha256(FREEZE / artifact["path"]) == artifact["sha256"]

check("Frozen artifact count", len(release["artifacts"]) == 422)

# 2. Load semantic review evidence

review = read_json(V / "13_semantic_review_evidence.json")

specs = review["frozen_feature_specifications"]
schema = review["implemented_feature_schema"]

frozen = specs["07_error_estimator_feature_sets.json"]
implemented = schema["feature_columns"]

numerical = specs["07_feature_numerical_policy.json"]
text_policy = specs["07_text_feature_definition.json"]
estimator = specs["07_error_estimator_configuration.json"]
selection = specs["08_model_selection_metric_policy.json"]

for filename, content in specs.items():

    matches = list(FREEZE.rglob(filename))

    check(
        f"Frozen specification: {filename}",
        len(matches) == 1
        and read_json(matches[0]) == content
    )

# 3. Explicit semantic name mapping

def canonical_name(name):

    if name.startswith("text__"):
        return name.removeprefix("text__")

    if name == "predicted_non_conformance":
        return "predicted_non_conformance_probability"

    if name.startswith(("parent__", "child__")):

        level, suffix = name.split("__", 1)

        aliases = {
            "mean_entropy": "mean_binary_entropy",
            "maximum_entropy": "maximum_binary_entropy",
            "top2_probability_margin": "top_two_margin",
            "trainable_fraction": "trainable_label_fraction",
            "minimum_predicted_prevalence":
                "minimum_predicted_label_frequency",
            "mean_predicted_prevalence":
                "mean_predicted_label_frequency",
            "maximum_predicted_prevalence":
                "maximum_predicted_label_frequency"
        }

        return f"{level}_{aliases.get(suffix, suffix)}"

    return name


mapping_rows = []
mappings = {}

for model_id, columns in implemented.items():

    canonical = [canonical_name(c) for c in columns]

    check(
        f"{model_id}: exact frozen feature order",
        canonical == frozen[model_id]
    )

    check(
        f"{model_id}: unique canonical columns",
        len(canonical) == len(set(canonical))
    )

    mappings[model_id] = dict(zip(columns, canonical))

    for old, new in zip(columns, canonical):

        mapping_rows.append({
            "estimator": model_id,
            "implemented_name": old,
            "canonical_name": new,
            "renamed": old != new
        })

rename_counts = (
    pd.DataFrame(mapping_rows)
    .groupby("estimator")["renamed"]
    .sum()
)

check(
    "58 E04 names reconciled",
    rename_counts["E04"] == 58
)

save_csv(
    T / "13A_canonical_feature_mapping.csv",
    mapping_rows
)

# 4. Numerical and estimator policy reconciliation

check(
    "Entropy base",
    schema["binary_entropy_base"]
    == numerical["entropy_log_base"] == 2
)

check(
    "Entropy range",
    numerical["entropy_range"] == [0.0, 1.0]
)

check(
    "Entropy endpoint convention",
    numerical["entropy_at_zero_or_one"] == 0.0
)

check(
    "Empty prediction frequency",
    schema["empty_prediction_prevalence_fallback"]
    == numerical["empty_prediction_frequency_value"]
    == 0.0
)

check(
    "Trainable-only uncertainty",
    schema["uncertainty_uses_trainable_targets_only"]
)

check(
    "OOF frequency scope",
    numerical["frequency_scope_oof"]
    == "Corresponding crossfit-fit population"
)

check(
    "Linguistic feature order",
    frozen["E03"][126:] == text_policy["feature_columns"]
)

check(
    "No learned text transformations",
    text_policy["learned_transformations_applied"] is False
)

check(
    "Frozen estimator configuration",
    estimator["model"] == "LogisticRegression"
    and estimator["penalty"] == "l2"
    and estimator["C"] == 1.0
    and estimator["solver"] == "lbfgs"
    and estimator["max_iter"] == 2000
    and estimator["random_state"] == 42
    and estimator["class_weight"] is None
    and estimator["scaling"] == "StandardScaler"
    and estimator["hyperparameter_search"] is False
)

check(
    "No in-sample performance reporting",
    estimator["in_sample_performance_reportable"] is False
)

check(
    "Primary comparison preserved",
    estimator["primary_comparison"] == ["E03", "E04"]
)

check(
    "Threshold preserved",
    selection["classification_threshold"]
    == schema["threshold"] == 0.5
)

check(
    "No gold operational features",
    schema["gold_targets_used_as_operational_features"]
    is False
)

# 5. Create reusable canonical adapter

adapter_path = (
    WORK / "scripts/dshc_canonical_features.py"
)

adapter_code = '''
import numpy as np

def canonical_name(name):

    if name.startswith("text__"):
        return name.removeprefix("text__")

    if name == "predicted_non_conformance":
        return "predicted_non_conformance_probability"

    if name.startswith(("parent__", "child__")):

        level, suffix = name.split("__", 1)

        aliases = {
            "mean_entropy": "mean_binary_entropy",
            "maximum_entropy": "maximum_binary_entropy",
            "top2_probability_margin": "top_two_margin",
            "trainable_fraction": "trainable_label_fraction",
            "minimum_predicted_prevalence":
                "minimum_predicted_label_frequency",
            "mean_predicted_prevalence":
                "mean_predicted_label_frequency",
            "maximum_predicted_prevalence":
                "maximum_predicted_label_frequency"
        }

        return f"{level}_{aliases.get(suffix, suffix)}"

    return name


def canonicalize(frame, expected_columns):

    converted = frame.rename(columns=canonical_name).copy()

    if list(converted.columns) != list(expected_columns):
        raise ValueError("Canonical schema mismatch")

    if not converted.columns.is_unique:
        raise ValueError("Duplicate canonical columns")

    if not np.isfinite(converted.to_numpy(dtype=float)).all():
        raise ValueError("Nonfinite feature values")

    return converted
'''

adapter_path.write_text(adapter_code.strip() + "\n")
SAVED.append(adapter_path)

from dshc_canonical_features import canonicalize

# 6. Export canonical development matrices

meta = schema["metadata_columns"]
counts = {1: 860, 2: 934, 3: 779}

profiles = []

for fold, expected in counts.items():

    frames = {}

    destination = OUT / "canonical_features" / f"fold_{fold}"
    destination.mkdir(parents=True, exist_ok=True)

    for model_id in implemented:

        source = (
            OUT / "features" / f"fold_{fold}" /
            f"11_{model_id}_development_features.csv"
        )

        old = pd.read_csv(
            source,
            dtype={c: str for c in meta[2:]},
            float_precision="round_trip"
        )

        values = old[implemented[model_id]]

        new = canonicalize(values, frozen[model_id])

        check(
            f"Fold {fold}/{model_id}: values preserved",
            np.array_equal(values.to_numpy(), new.to_numpy())
        )

        result = pd.concat([old[meta], new], axis=1)

        check(
            f"Fold {fold}/{model_id}: dimensions",
            len(result) == expected
            and result["requirementID"].is_unique
        )

        path = destination / f"13A_{model_id}_features.csv"

        save_csv(path, result)

        restored = pd.read_csv(
            path,
            dtype={c: str for c in meta[2:]},
            float_precision="round_trip"
        )

        check(
            f"Fold {fold}/{model_id}: saved values preserved",
            np.array_equal(
                restored[frozen[model_id]].to_numpy(),
                values.to_numpy()
            )
            and restored[meta].equals(old[meta])
        )

        frames[model_id] = restored

        profiles.append({
            "outer_fold": fold,
            "estimator": model_id,
            "records": expected,
            "dimensions": len(frozen[model_id]),
            "numerical_values_preserved": True
        })

    check(
        f"Fold {fold}: canonical E03/E04 equality",
        frames["E03"].equals(
            frames["E04"].drop(
                columns="predicted_non_conformance_probability"
            )
        )
    )

save_csv(T / "13A_canonical_feature_profiles.csv", profiles)

# 7. Record registered estimator configurations

dimensions = {
    name: len(columns)
    for name, columns in frozen.items()
}

check(
    "All registered estimator dimensions",
    dimensions == {
        "E00": 1,
        "E01": 116,
        "E02": 126,
        "E03": 155,
        "E04": 156,
        "E05": 157,
        "E06": 158,
        "E07": 156,
        "E08": 29,
        "E09": 1
    }
)

config = {
    "feature_columns": frozen,
    "feature_dimensions": dimensions,
    "implemented_estimators": list(implemented),
    "pending_estimators": [
        "E05", "E06", "E07", "E08", "E09"
    ],
    "oracle_only_estimators": ["E07"],
    "primary_comparison": ["E03", "E04"],
    "primary_error_target": "child_exact_set_error",
    "classifier": "B02",
    "primary_defect_predictor": "D02",
    "estimator_configuration": {
        **estimator,
        "training_error_target": "child_exact_set_error",
        "configuration_finalized": True
    },
    "top_two_margin_if_fewer_than_two_labels": 0.0,
    "classification_threshold": 0.5,
    "outer_test_access": False,
    "reserved_calibration_access": False
}

save_json(C / "13A_canonical_feature_contract.json", config)

# 8. Validate approved amendment

approval = read_json(
    V / "10_scientific_baseline_approval_manifest.json"
)

amendment = read_json(ROOT / approval["approved_amendment_path"])

check(
    "Approved baseline amendment",
    approval["researcher_explicit_approval"]
    and approval["baseline_protocol_amendment_approved"]
    and amendment["primary_classifier"] == "B02"
    and amendment["primary_defect_predictor"] == "D02"
)

check(
    "Reserved partitions remain blocked",
    not amendment["outer_test_execution_authorized"]
    and not amendment["reserved_calibration_access_authorized"]
)

# 9. Final artifact preservation

for relative, expected in VERIFIED.items():
    assert sha256(ROOT / relative) == expected

for artifact in release["artifacts"]:
    assert sha256(FREEZE / artifact["path"]) == artifact["sha256"]

check(
    "Original frozen release preserved",
    sha256(release_path) == release_hash
)

check("Inherited artifacts preserved", True)

save_csv(T / "13A_semantic_validation_checks.csv", CHECKS)

# 10. Scientific closure record

approved = args.approve_closure

summary = {
    "research_name": "DSHC",
    "phase": 4,
    "script": "13A",
    "created_at": datetime.now(timezone.utc).isoformat(),
    "verified_inherited_artifacts": len(VERIFIED),
    "frozen_artifacts_verified": 422,
    "canonical_feature_files": len(profiles),
    "development_oof_slots": 2573,
    "validation_checks": len(CHECKS),
    "all_validation_checks_passed": True,
    "feature_naming_reconciled": True,
    "numerical_values_preserved": True,
    "semantic_review_completed": True,
    "primary_classifier": "B02",
    "primary_defect_predictor": "D02",
    "primary_defect": "non_conformance",
    "researcher_explicit_closure_approval": approved,
    "phase4_scientific_closure_approved": approved,
    "phase5_development_implementation_authorized": approved,
    "error_estimator_training_authorized": False,
    "outer_test_execution_authorized": False,
    "reserved_calibration_access_authorized": False,
    "full_transformer_budget_authorized": False,
    "model_training_performed": False,
    "empirical_hypotheses_tested": False,
    "frozen_artifacts_modified": False,
    "exported_artifacts": [
        {
            "path": str(path.relative_to(ROOT)),
            "sha256": sha256(path)
        }
        for path in SAVED
    ]
}

save_json(
    V / "13A_phase4_scientific_closure_manifest.json",
    summary
)

# Compact terminal output

print("\nFEATURE NAME RECONCILIATION")
print(rename_counts.to_string())

print("\n" + "=" * 72)
print("13A | FINAL SCIENTIFIC CLOSURE SUMMARY")
print("=" * 72)

print(f"Inherited artifacts verified : {len(VERIFIED)}")
print("Frozen artifacts verified    : 422")
print(f"Canonical feature files      : {len(profiles)}")
print("Development OOF slots        : 2573")
print(f"Validation checks            : {len(CHECKS)}")
print("Failed validation checks     : 0")
print("Numerical values modified    : NO")
print("Semantic reconciliation      : COMPLETED")

print("\nRESEARCH STATUS")
print("Primary classifier           : B02")
print("Primary defect predictor     : D02")
print("Phase 4 scientific closure   :", 
      "APPROVED" if approved else "PENDING")
print("Phase 5 implementation       :", 
      "AUTHORIZED" if approved else "BLOCKED")
print("Error estimator training     : NOT STARTED")
print("Outer test access            : BLOCKED")
print("Research hypotheses tested   : NO")
