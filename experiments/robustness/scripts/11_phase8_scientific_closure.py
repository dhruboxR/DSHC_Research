import argparse
import hashlib
import json

from pathlib import Path
from datetime import datetime, timezone

import pandas as pd
import numpy as np


# ============================================================
# CONFIGURATION
# ============================================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--approve-closure",
    action="store_true"
)

args = parser.parse_args()

ROOT = Path.cwd()

WORK = ROOT / "experiments/robustness"

TABLES = WORK / "outputs/tables"
VALIDATED = WORK / "outputs/validated"
CONFIGS = WORK / "configs"

FREEZE = (
    ROOT /
    "dataset/preparation/outputs/frozen/DSHC_v1"
)

CHECKS = []
SAVED = []
VERIFIED = {}
FROZEN_HASHES = {}


# ============================================================
# UTILITIES
# ============================================================

def check(name, condition):

    passed = bool(condition)

    CHECKS.append({
        "validation": name,
        "passed": passed
    })

    if not passed:
        raise RuntimeError(name)


def relative(path):
    return str(path.relative_to(ROOT))


def sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as handle:

        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def save_csv(data, path):

    pd.DataFrame(data).to_csv(
        path,
        index=False
    )

    SAVED.append(path)


def save_json(data, path):

    path.write_text(
        json.dumps(data, indent=2) + "\n"
    )

    SAVED.append(path)


# ============================================================
# 1. VERIFY PHASE 8 MANIFESTS
# ============================================================

print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 8 | ABLATION AND ROBUSTNESS EVALUATION")
print("11 | FINAL READINESS AND SCIENTIFIC CLOSURE")
print("=" * 72)

manifest_paths = [

    path

    for path in sorted(
        VALIDATED.glob("*manifest.json")
    )

    if not path.name.startswith("11_")

]

required_prefixes = [

    "00_", "01_", "02_", "02A_",

    "03C_", "03D_", "03E_",

    "04_", "05_", "06_", "06A_",

    "07_", "07A_", "08_", "08A_",

    "09_", "09A_", "10_"

]

for prefix in required_prefixes:

    check(
        f"Required execution manifest: {prefix}",
        any(
            path.name.startswith(prefix)

            for path in manifest_paths
        )
    )

manifest_register = []

for path in manifest_paths:

    manifest = json.loads(
        path.read_text()
    )

    check(
        f"Manifest validation: {path.name}",
        manifest.get(
            "all_validation_checks_passed",
            manifest.get("validation_passed", False)
        ) is True
    )

    artifacts = manifest["exported_artifacts"]

    if isinstance(artifacts, dict):

        artifacts = [

            {
                "path": name,
                "sha256": (
                    value["sha256"]
                    if isinstance(value, dict)
                    else value
                )
            }

            for name, value in artifacts.items()

        ]

    for item in artifacts:

        target = ROOT / item["path"]

        check(
            f"Inherited artifact exists: {item['path']}",
            target.is_file()
        )

        check(
            f"Inherited checksum: {item['path']}",
            sha256(target) == item["sha256"]
        )

        VERIFIED[relative(target)] = item["sha256"]

    manifest_register.append({

        "manifest": relative(path),

        "sha256": sha256(path),

        "registered_artifacts": len(artifacts),

        "validation_passed": True

    })


# ============================================================
# 2. VERIFY FROZEN RELEASE
# ============================================================

release_path = (
    FREEZE / "DSHC_v1_release_manifest.json"
)

release_hash = sha256(release_path)

check(
    "Frozen release manifest checksum",
    release_hash ==
    "a109f60d8e1aec0cf51440acf0724379ab0724a81796bf8dbb37790d8d81511b"
)

release = json.loads(
    release_path.read_text()
)

check(
    "Frozen artifact count",
    len(release["artifacts"]) == 422
)

for item in release["artifacts"]:

    path = FREEZE / item["path"]

    check(
        f"Frozen artifact: {item['path']}",
        path.is_file()
        and sha256(path) == item["sha256"]
    )

    FROZEN_HASHES[path] = item["sha256"]


# ============================================================
# 3. VERIFY SCIENTIFIC EVIDENCE
# ============================================================

summary = pd.read_csv(
    TABLES / "10_integrated_robustness_results.csv"
)

findings = pd.read_csv(
    TABLES / "10_robustness_findings_register.csv"
)

limitations = pd.read_csv(
    TABLES / "10_robustness_limitation_register.csv"
)

readiness = pd.read_csv(
    TABLES / "10_robustness_readiness_register.csv"
)

integration = json.loads(

    (
        VALIDATED /
        "10_integrated_robustness_manifest.json"
    ).read_text()

)

check(
    "Integrated findings completed",
    integration["integrated_findings_completed"]
    is True
)

check(
    "Four robustness classifier configurations",
    set(summary["configuration"]) ==
    {"B02", "R-B01", "R-B02", "R-B03"}
)

check(
    "Scientific findings preserved",
    len(findings) == 8
)

check(
    "Research limitations preserved",
    len(limitations) == 9
)

check(
    "Readiness components preserved",
    len(readiness) == 10
)

check(
    "Development evidence not confirmatory",
    summary["confirmatory_evidence"]
    .astype(str)
    .str.lower()
    .eq("false")
    .all()
)

results = summary.set_index(
    "configuration"
)

check(
    "B02 primary coverage infeasible",
    results.loc[
        "B02", "feasible_80_folds"
    ] == 0
)

check(
    "R-B01 primary coverage infeasible",
    results.loc[
        "R-B01", "feasible_80_folds"
    ] == 0
)

check(
    "Nested threshold feasibility preserved",
    results.loc[
        ["R-B02", "R-B03"],
        "feasible_80_folds"
    ].eq(3).all()
)

check(
    "Infeasible primary risks remain undefined",
    results.loc[
        ["B02", "R-B01"],
        "coverage_80_risk_difference_S05_minus_S04"
    ].isna().all()
)

common_difference = results[
    "coverage_20_risk_difference_S05_minus_S04"
]

check(
    "Mixed policy findings preserved",
    (common_difference < 0).any()
    and (common_difference > 0).any()
)

check(
    "Primary classifier preserved",
    integration["primary_classifier"] == "B02"
)

check(
    "Primary selective comparison preserved",
    integration["primary_selective_comparison"]
    == ["S04", "S05"]
)

check(
    "Original coverage target preserved",
    integration["primary_coverage"] == 0.8
)

for field in [

    "primary_hypotheses_tested",

    "independent_evaluation_performed",

    "reserved_calibration_access_authorized",

    "outer_test_access_authorized"

]:

    check(
        f"Restricted research operation: {field}",
        integration[field] is False
    )


# ============================================================
# 4. TECHNICAL READINESS GATES
# ============================================================

gates = [

    ("G01", "Frozen dataset integrity"),

    ("G02", "Inherited artifact integrity"),

    ("G03", "Baseline failure assessment"),

    ("G04", "Traditional classifier robustness"),

    ("G05", "Nested threshold selection"),

    ("G06", "Candidate coverage and loss evaluation"),

    ("G07", "Threshold-aware feature reconstruction"),

    ("G08", "Matched error estimator implementation"),

    ("G09", "Matched action-risk implementation"),

    ("G10", "Retrospective selective policy diagnostics"),

    ("G11", "Integrated findings and limitations"),

    ("G12", "Primary research protocol preservation")

]

gate_register = [

    {
        "gate_id": gate_id,
        "gate": name,
        "status": "PASS"
    }

    for gate_id, name in gates

]


# ============================================================
# 5. OUTSTANDING RESEARCH REQUIREMENTS
# ============================================================

requirements = [

    (
        "FR01",

        "Complete leakage-controlled independent "
        "inference integration."
    ),

    (
        "FR02",

        "Reconcile registered secondary selective policies."
    ),

    (
        "FR03",

        "Reconcile mandatory annotation sensitivity populations."
    ),

    (
        "FR04",

        "Complete hierarchical backoff-cost sensitivity integration."
    ),

    (
        "FR05",

        "Prepare final defect-error association inference "
        "with explicit separation handling."
    ),

    (
        "FR06",

        "Prepare independent E03/E04 error-prediction comparisons."
    ),

    (
        "FR07",

        "Prepare independent S04/S05 policy comparisons "
        "with explicit infeasible coverage handling."
    ),

    (
        "FR08",

        "Validate the registered paired cluster bootstrap "
        "on synthetic inputs before final execution."
    ),

    (
        "FR09",

        "Reconcile inherited methodological requirements "
        "from earlier phases."
    ),

    (
        "FR10",

        "Obtain separate authorization before accessing "
        "reserved calibration or outer test partitions."
    )

]

remaining = [

    {
        "requirement_id": requirement_id,

        "requirement": description,

        "status": "OPEN"

    }

    for requirement_id, description in requirements

]


# ============================================================
# 6. REGISTER SCIENTIFIC CLOSURE
# ============================================================

closure = {

    "research_name": "DSHC",

    "phase": 8,

    "closure_timestamp": datetime.now(
        timezone.utc
    ).isoformat(),

    "technical_readiness_passed": True,

    "technical_readiness_gates": 12,

    "researcher_explicit_approval":
        args.approve_closure,

    "phase8_scientific_closure_approved":
        args.approve_closure,

    "phase8_traditional_robustness_completed":
        True,

    "primary_classifier": "B02",

    "primary_defect_predictor": "D02",

    "primary_error_comparison": [
        "E03", "E04"
    ],

    "primary_selective_comparison": [
        "S04", "S05"
    ],

    "primary_classification_threshold": 0.5,

    "primary_coverage": 0.8,

    "robustness_variants": {

        "R-B01": "EXPLORATORY",

        "R-B02": "EXPLORATORY",

        "R-B03": "EXPLORATORY"

    },

    "primary_classifier_replaced": False,

    "research_hypotheses_modified": False,

    "negative_findings_preserved": True,

    "independent_defect_benefit_established": False,

    "full_transformer_extension": "DEFERRED",

    "primary_hypotheses_tested": False,

    "next_phase_planning_authorized":
        args.approve_closure,

    "next_phase_empirical_execution_authorized":
        False,

    "formal_hypothesis_testing_authorized": False,

    "reserved_calibration_access_authorized": False,

    "outer_test_access_authorized": False,

    "frozen_release_manifest_sha256": release_hash,

    "frozen_artifacts_modified": False,

    "outstanding_requirements": len(remaining)

}


# ============================================================
# 7. FINAL ARTIFACT PRESERVATION
# ============================================================

for path, expected in FROZEN_HASHES.items():

    check(
        f"Frozen artifact preserved: {relative(path)}",
        sha256(path) == expected
    )

for name, expected in VERIFIED.items():

    check(
        f"Inherited artifact preserved: {name}",
        sha256(ROOT / name) == expected
    )

for item in manifest_register:

    check(
        f"Inherited manifest preserved: {item['manifest']}",
        sha256(ROOT / item["manifest"])
        == item["sha256"]
    )

check(
    "Frozen release manifest preserved",
    sha256(release_path) == release_hash
)


# ============================================================
# 8. SAVE CLOSURE ARTIFACTS
# ============================================================

save_csv(

    manifest_register,

    TABLES /
    "11_phase8_manifest_register.csv"

)

save_csv(

    gate_register,

    TABLES /
    "11_phase8_readiness_gates.csv"

)

save_csv(

    remaining,

    TABLES /
    "11_final_evaluation_requirements.csv"

)

save_json(

    closure,

    CONFIGS /
    "11_phase8_scientific_closure.json"

)

save_csv(

    CHECKS,

    TABLES /
    "11_phase8_closure_validation_checks.csv"

)

save_json({

    "script": "11_phase8_scientific_closure",

    "all_validation_checks_passed": True,

    "phase8_scientific_closure_approved":
        args.approve_closure,

    "technical_readiness_gates": 12,

    "technical_readiness_gates_passed": 12,

    "phase8_manifests_verified": len(manifest_paths),

    "inherited_artifacts_verified": len(VERIFIED),

    "frozen_artifacts_verified": 422,

    "outstanding_requirements": len(remaining),

    "next_phase_planning_authorized":
        args.approve_closure,

    "independent_evaluation_authorized": False,

    "formal_hypothesis_testing_authorized": False,

    "reserved_calibration_access_authorized": False,

    "outer_test_access_authorized": False,

    "validation_checks": len(CHECKS),

    "exported_artifacts": [

        {
            "path": relative(path),
            "sha256": sha256(path)
        }

        for path in SAVED

    ]

}, VALIDATED /
   "11_phase8_scientific_closure_manifest.json")


# ============================================================
# 9. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 72)
print("11 | FINAL PHASE 8 SCIENTIFIC CLOSURE SUMMARY")
print("=" * 72)

print(
    f"Phase 8 manifests verified   : {len(manifest_paths)}"
)

print(
    f"Inherited artifacts verified : {len(VERIFIED)}"
)

print("Frozen artifacts verified    : 422")
print("Technical readiness gates    : 12/12")
print("Classifier configurations    : 4")
print("Scientific findings          : 8")
print("Research limitations         : 9")

print(
    f"Outstanding requirements     : {len(remaining)}"
)

print(
    f"Validation checks            : {len(CHECKS)}"
)

print("Failed validation checks     : 0")

print("\nRESEARCH STATUS")

print("Phase 8 traditional robustness: COMPLETED")
print("Coverage limitation            : QUANTIFIED")
print("Negative findings              : PRESERVED")
print("Independent defect benefit     : NOT ESTABLISHED")
print("Primary classifier             : B02 PRESERVED")
print("Primary defect predictor       : D02 PRESERVED")
print("Primary error comparison       : E03 VS E04")
print("Primary selective comparison   : S04 VS S05")
print("Primary coverage target        : 80% PRESERVED")
print("Full transformer extension     : DEFERRED")

print(
    "Phase 8 scientific closure     : "
    + (
        "APPROVED"
        if args.approve_closure
        else "PENDING APPROVAL"
    )
)

print(
    "Next phase planning            : "
    + (
        "AUTHORIZED"
        if args.approve_closure
        else "BLOCKED"
    )
)

print("Independent evaluation         : BLOCKED")
print("Primary hypotheses H1/H2/H3     : UNTESTED")
print("Formal hypothesis testing      : BLOCKED")
print("Reserved calibration access     : BLOCKED")
print("Outer test access               : BLOCKED")
print("Frozen artifacts modified       : NO")

print("\n" + "=" * 72)
print("11 | PHASE 8 SCIENTIFIC CLOSURE REVIEW COMPLETED")
print("=" * 72)
