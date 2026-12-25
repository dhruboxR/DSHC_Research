import hashlib
import itertools
import json
import sys

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path.cwd()
WORK = ROOT / "experiments/independent_evaluation"

FROZEN = (
    ROOT / "dataset/preparation/outputs/frozen/DSHC_v1"
)

CONFIG = WORK / "configs"
TABLES = WORK / "outputs/tables"
VALIDATED = WORK / "outputs/validated"

CHECKS = []
SOURCES = {}
SAVED = []


def check(name, condition):

    condition = bool(condition)

    CHECKS.append({
        "check": name,
        "status": "PASS" if condition else "FAIL"
    })

    if not condition:
        raise RuntimeError(name)


def sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as handle:

        for chunk in iter(
            lambda: handle.read(1048576), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def relative(path):
    return str(path.relative_to(ROOT))


def register(path):

    check(
        f"Source available: {path.name}",
        path.is_file()
    )

    SOURCES[relative(path)] = sha256(path)


def locate(name):

    matches = list(FROZEN.rglob(name))

    check(
        f"Unique frozen source: {name}",
        len(matches) == 1
    )

    register(matches[0])

    return matches[0]


def save_json(path, data):

    path.write_text(
        json.dumps(data, indent=2) + "\n"
    )

    SAVED.append(path)


def save_csv(path, data):

    pd.DataFrame(data).to_csv(
        path, index=False
    )

    SAVED.append(path)


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 9 | INDEPENDENT EVALUATION INTEGRATION")
print("06 | ANNOTATION AND LOSS SENSITIVITY")
print("=" * 72)


# ----------------------------------------------------------
# 1. Frozen artifact verification
# ----------------------------------------------------------

release_path = (
    FROZEN / "DSHC_v1_release_manifest.json"
)

check(
    "Frozen release manifest unchanged",
    sha256(release_path) ==
    "a109f60d8e1aec0cf51440acf0724379"
    "ab0724a81796bf8dbb37790d8d81511b"
)

release = json.loads(
    release_path.read_text()
)

check(
    "Frozen artifact count",
    len(release["artifacts"]) == 422
)

frozen_hashes = {}

for item in release["artifacts"]:

    path = FROZEN / item["path"]

    check(
        f"Frozen checksum: {item['path']}",
        path.is_file()
        and sha256(path) == item["sha256"]
    )

    frozen_hashes[path] = item["sha256"]


# ----------------------------------------------------------
# 2. Verify approved calibration protocol
# ----------------------------------------------------------

contract_path = (
    CONFIG / "05C_final_calibration_protocol.json"
)

manifest_path = (
    VALIDATED /
    "05C_final_calibration_protocol_manifest.json"
)

register(contract_path)
register(manifest_path)

calibration = json.loads(
    contract_path.read_text()
)

manifest = json.loads(
    manifest_path.read_text()
)

inventory = {
    item["path"]: item["sha256"]
    for item in manifest["artifacts"]
}

check(
    "Calibration contract checksum",
    inventory[relative(contract_path)]
    == sha256(contract_path)
)

check(
    "Calibration protocol approved",
    calibration["researcher_explicit_approval"]
)

for key in [
    "additional_training_authorized",
    "independent_prediction_authorized",
    "reserved_calibration_access_authorized",
    "outer_test_access_authorized"
]:

    check(
        f"Protected authorization: {key}",
        calibration[key] is False
    )


# ----------------------------------------------------------
# 3. Recover frozen annotation version policy
# ----------------------------------------------------------

annotation = json.loads(
    locate(
        "11C_annotation_version_policy.json"
    ).read_text()
)

specification = json.loads(
    locate(
        "11C_final_experimental_specification.json"
    ).read_text()
)

annotation_spec = specification[
    "annotation_policy"
]

check(
    "Annotation version policy approved",
    annotation["annotation_version_policy_approved"]
    is True
)

check(
    "Primary population preserved",
    specification["population"]["primary_records"]
    == 1726
)

annotation_sources = []

for path in sorted(FROZEN.rglob("*")):

    if path.suffix not in [
        ".csv", ".json", ".md"
    ]:
        continue

    if not any(
        term in path.name.lower()
        for term in [
            "annotation",
            "sensitivity",
            "consensus",
            "version"
        ]
    ):
        continue

    if not path.is_file():
        continue

    register(path)

    annotation_sources.append({
        "source": relative(path),
        "sha256": sha256(path),
        "inspection_scope": "Metadata and checksum only"
    })

# No annotation records or reserved outcomes are loaded.


# ----------------------------------------------------------
# 4. Recover frozen hierarchical loss policy
# ----------------------------------------------------------

loss_policy = json.loads(
    locate(
        "08_hierarchical_loss_policy.json"
    ).read_text()
)

check(
    "Primary back-off cost preserved",
    loss_policy["correct_parent_backoff_cost"] == 0.5
)

check(
    "Registered back-off sensitivity values",
    loss_policy["backoff_cost_sensitivity"]
    == [0.25, 0.5, 0.75]
)

metrics_path = locate(
    "dshc_evaluation_metrics.py"
)

sys.path.insert(
    0, str(metrics_path.parent)
)

from dshc_evaluation_metrics import (
    selective_metrics,
    hierarchical_decision_loss
)

taxonomy = json.loads(
    locate(
        "03_hierarchical_taxonomy.json"
    ).read_text()
)

child_to_parent = taxonomy[
    "child_to_parent"
]

child = taxonomy["child_labels"][0]

parent = child_to_parent[child]


# ----------------------------------------------------------
# 5. Synthetic fixed-policy decision fixtures
# ----------------------------------------------------------

gold = [
    {child},
    {child},
    {child},
    {child}
]

predicted = [
    {child},
    {parent},
    set(),
    set()
]

retained = np.array([
    True, True, False, False
])

cost_values = [
    0.25, 0.50, 0.75
]

profiles = []

for backoff_cost, review_cost in itertools.product(
    cost_values, cost_values
):

    result = selective_metrics(
        gold_sets=gold,
        predicted_sets=predicted,
        retained=retained,
        child_to_parent=child_to_parent,
        backoff_cost=backoff_cost,
        review_cost=review_cost
    )

    expected_risk = backoff_cost / 2

    expected_cost = (
        backoff_cost + 2 * review_cost
    ) / 4

    prefix = (
        f"Backoff={backoff_cost}/"
        f"Review={review_cost}"
    )

    check(
        f"{prefix}: hierarchical risk",
        np.isclose(
            result["selective_risk"],
            expected_risk
        )
    )

    check(
        f"{prefix}: overall decision cost",
        np.isclose(
            result["overall_decision_cost"],
            expected_cost
        )
    )

    check(
        f"{prefix}: fixed coverage preserved",
        np.isclose(result["coverage"], 0.5)
    )

    check(
        f"{prefix}: fixed specificity preserved",
        np.isclose(result["specificity"], 0.5)
    )

    check(
        f"{prefix}: fixed recall preserved",
        np.isclose(
            result["correct_child_recall"],
            0.25
        )
    )

    profiles.append({
        "backoff_cost": backoff_cost,
        "review_cost": review_cost,
        "coverage": result["coverage"],
        "selective_risk": result["selective_risk"],
        "specificity": result["specificity"],
        "correct_child_recall":
            result["correct_child_recall"],
        "overall_decision_cost":
            result["overall_decision_cost"],
        "evaluation_role": "SYNTHETIC_ONLY"
    })


# ----------------------------------------------------------
# 6. Hierarchical loss invariants
# ----------------------------------------------------------

for cost in cost_values:

    exact = hierarchical_decision_loss(
        {child},
        {child},
        child_to_parent,
        backoff_cost=cost
    )

    backed_off = hierarchical_decision_loss(
        {child},
        {parent},
        child_to_parent,
        backoff_cost=cost
    )

    empty = hierarchical_decision_loss(
        {child},
        set(),
        child_to_parent,
        backoff_cost=cost
    )

    check(
        f"Cost {cost}: exact child loss unchanged",
        exact["loss"] == 0.0
    )

    check(
        f"Cost {cost}: correct parent cost",
        np.isclose(
            backed_off["loss"], cost
        )
    )

    check(
        f"Cost {cost}: empty prediction unit loss",
        empty["loss"] == 1.0
    )


# ----------------------------------------------------------
# 7. Confirm review cost affects overall cost only
# ----------------------------------------------------------

frame = pd.DataFrame(profiles)

for backoff_cost in cost_values:

    subset = frame.loc[
        frame["backoff_cost"].eq(backoff_cost)
    ]

    check(
        f"Backoff {backoff_cost}: review cost does not change retained risk",
        subset["selective_risk"].nunique() == 1
    )

    check(
        f"Backoff {backoff_cost}: review cost changes overall cost",
        np.all(
            np.diff(
                subset.sort_values("review_cost")[
                    "overall_decision_cost"
                ]
            ) > 0
        )
    )


# ----------------------------------------------------------
# 8. Artifact preservation
# ----------------------------------------------------------

for path, expected in frozen_hashes.items():

    check(
        f"Frozen artifact preserved: {path.name}",
        sha256(path) == expected
    )

for source, expected in SOURCES.items():

    check(
        f"Inherited artifact preserved: {source}",
        sha256(ROOT / source) == expected
    )


# ----------------------------------------------------------
# 9. Save outputs
# ----------------------------------------------------------

save_csv(
    TABLES / "06_annotation_source_register.csv",
    annotation_sources
)

save_csv(
    TABLES / "06_synthetic_loss_sensitivity.csv",
    profiles
)

save_csv(
    TABLES / "06_validation_checks.csv",
    CHECKS
)

save_json(
    CONFIG / "06_annotation_loss_sensitivity_contract.json",
    {
        "research_name": "DSHC",
        "annotation_version_policy": annotation,
        "annotation_specification": annotation_spec,

        "primary_population": 1726,
        "primary_classifier": "B02",
        "primary_defect_predictor": "D02",
        "primary_backoff_cost": 0.50,
        "primary_review_cost": 0.50,

        "backoff_cost_grid": cost_values,
        "review_cost_grid": cost_values,

        "proposed_sensitivity_design": (
            "Fixed trained models and fixed policy decisions; "
            "full factorial evaluation cost sensitivity"
        ),

        "loss_sensitivity_grid": 9,

        "synthetic_loss_sensitivity_validated": True,
        "annotation_policy_recovered": True,
        "annotation_subset_alignment_validated": False,
        "empirical_annotation_sensitivity_performed": False,

        "gold_operational_inputs": False,
        "additional_training_authorized": False,
        "independent_prediction_authorized": False,
        "reserved_calibration_access_authorized": False,
        "outer_test_access_authorized": False,
        "hypotheses_tested": False,

        "source_artifacts": SOURCES
    }
)

save_json(
    VALIDATED /
    "06_annotation_loss_sensitivity_manifest.json",
    {
        "status": "COMPLETED",
        "frozen_artifacts_verified": 422,
        "annotation_sources_recovered":
            len(annotation_sources),
        "loss_sensitivity_configurations":
            len(profiles),
        "validation_checks": len(CHECKS),
        "failed_validation_checks": 0,
        "input_artifacts": SOURCES,
        "artifacts": [
            {
                "path": relative(path),
                "sha256": sha256(path)
            }
            for path in SAVED
        ],
        "model_training_performed": False,
        "reserved_data_loaded": False
    }
)


# ----------------------------------------------------------
# 10. Compact final summary
# ----------------------------------------------------------

print("\n" + "=" * 72)
print("06 | FINAL ANNOTATION AND LOSS SENSITIVITY SUMMARY")
print("=" * 72)

print("Frozen artifacts verified    : 422")
print(
    "Annotation sources recovered :",
    len(annotation_sources)
)
print(
    "Loss sensitivity combinations:",
    len(profiles)
)
print(f"Validation checks            : {len(CHECKS)}")
print("Failed validation checks     : 0")

print("\nCONTROLLED LOSS SENSITIVITY")

print(
    frame[[
        "backoff_cost",
        "review_cost",
        "selective_risk",
        "overall_decision_cost"
    ]].round(4).to_string(index=False)
)

print("\nFROZEN ANNOTATION SPECIFICATION")

print(
    json.dumps(annotation_spec, indent=2)
)

print("\nRESEARCH STATUS")
print("Annotation version policy    : RECOVERED")
print("Annotation subset alignment  : PENDING")
print("Hierarchical loss sensitivity: SYNTHETIC VALIDATED")
print("Review cost sensitivity      : SYNTHETIC VALIDATED")
print("Primary loss configuration   : PRESERVED")
print("Additional model training    : NO")
print("Empirical sensitivity analysis: NOT PERFORMED")
print("Reserved calibration access  : BLOCKED")
print("Outer test access            : BLOCKED")
print("Frozen artifacts modified    : NO")

print("\n" + "=" * 72)
print("06 | ANNOTATION AND LOSS SENSITIVITY COMPLETED")
print("=" * 72)
