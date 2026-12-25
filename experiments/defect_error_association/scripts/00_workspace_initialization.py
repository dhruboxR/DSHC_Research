from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json

import pandas as pd

ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"

BASE = ROOT / "experiments/baselines"
WORK = ROOT / "experiments/defect_error_association"
OUT = WORK / "outputs"

V = OUT / "validated"
T = OUT / "tables"

FREEZE = ROOT / "dataset/preparation/outputs/frozen/DSHC_v1"

CHECKS = []
SAVED = []
VERIFIED = {}


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)

    return h.hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def check(name, condition):

    passed = bool(condition)

    CHECKS.append({
        "check": name,
        "status": "PASS" if passed else "FAIL"
    })

    if not passed:
        raise RuntimeError(name)


def save_json(path, data):

    path.write_text(json.dumps(data, indent=2))
    SAVED.append(path)


def save_csv(path, data):

    pd.DataFrame(data).to_csv(path, index=False)
    SAVED.append(path)


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 5 | DEFECT-ERROR ASSOCIATION")
print("00 | WORKSPACE INITIALIZATION")
print("=" * 72)

# 1. Workspace validation

directories = [
    WORK / "scripts",
    WORK / "configs",
    WORK / "models",
    OUT / "reports",
    OUT / "tables",
    OUT / "figures",
    OUT / "validated",
    OUT / "metrics"
]

for path in directories:

    check(
        f"Workspace: {path.name}",
        path.is_dir()
    )

# 2. Verify Phase 4 artifacts

manifests = {}

for path in sorted(
    (BASE / "outputs/validated").glob("*manifest.json")
):

    manifest = read_json(path)

    if "exported_artifacts" not in manifest:
        continue

    script = str(manifest["script"])

    check(
        f"Phase 4 script {script}",
        manifest["all_validation_checks_passed"]
    )

    check(
        f"Unique manifest {script}",
        script not in manifests
    )

    manifests[script] = manifest

    for artifact in manifest["exported_artifacts"]:

        relative = artifact["path"]
        expected = artifact["sha256"]

        assert sha256(ROOT / relative) == expected, relative

        if relative in VERIFIED:
            assert VERIFIED[relative] == expected

        VERIFIED[relative] = expected

required = {
    f"{i:02d}" for i in range(14)
} | {"08A", "08B", "08C", "08D", "13A"}

check(
    "All Phase 4 scripts verified",
    required <= set(manifests)
)

# 3. Scientific closure authorization

closure = manifests["13A"]

check(
    "Phase 4 scientific closure approved",
    closure["phase4_scientific_closure_approved"]
)

check(
    "Researcher approval recorded",
    closure["researcher_explicit_closure_approval"]
)

check(
    "Phase 5 implementation authorized",
    closure["phase5_development_implementation_authorized"]
)

check(
    "Primary classifier B02",
    closure["primary_classifier"] == "B02"
)

check(
    "Primary defect predictor D02",
    closure["primary_defect_predictor"] == "D02"
)

check(
    "Reserved partitions blocked",
    not closure["outer_test_execution_authorized"]
    and not closure["reserved_calibration_access_authorized"]
)

# 4. Frozen dataset integrity

release_path = FREEZE / "DSHC_v1_release_manifest.json"
release = read_json(release_path)

release_hash = sha256(release_path)

check(
    "Original frozen release unchanged",
    release_hash ==
    manifests["00"]["frozen_release_manifest_sha256"]
)

for artifact in release["artifacts"]:

    assert sha256(
        FREEZE / artifact["path"]
    ) == artifact["sha256"]

check(
    "Frozen artifact count",
    len(release["artifacts"]) == 422
)

# 5. Development supervision availability

meta = [
    "outer_fold",
    "crossfit_fold",
    "requirementID",
    "projectID",
    "leakage_group"
]

profiles = []

for fold, expected in {1: 860, 2: 934, 3: 779}.items():

    target_path = (
        BASE / "outputs/metrics/error_targets" /
        f"fold_{fold}/12_development_error_targets.csv"
    )

    gold_path = (
        BASE / "outputs/metrics/integrated" /
        f"fold_{fold}/06_traditional_gold_outcomes.csv"
    )

    dtype = {
        "requirementID": str,
        "projectID": str,
        "leakage_group": str
    }

    errors = pd.read_csv(target_path, dtype=dtype)
    gold = pd.read_csv(gold_path, dtype=dtype)

    errors = errors.sort_values(meta[:3]).reset_index(drop=True)
    gold = gold.sort_values(meta[:3]).reset_index(drop=True)

    check(
        f"Fold {fold}: expected records",
        len(errors) == len(gold) == expected
    )

    check(
        f"Fold {fold}: metadata alignment",
        errors[meta].equals(gold[meta])
    )

    check(
        f"Fold {fold}: unique requirement identifiers",
        errors["requirementID"].is_unique
    )

    for target in [
        "non_conformance",
        "non_singularity",
        "ambiguity_cue_present"
    ]:

        check(
            f"Fold {fold}: binary defect {target}",
            gold[target].isin([0, 1]).all()
        )

    check(
        f"Fold {fold}: binary classification error",
        errors["child_exact_set_error"].isin([0, 1]).all()
    )

    profiles.append({
        "outer_fold": fold,
        "development_records": expected,
        "projects": errors["projectID"].nunique(),
        "leakage_components": errors["leakage_group"].nunique(),
        "error_records": int(
            errors["child_exact_set_error"].sum()
        ),
        "correct_records": int(
            errors["child_exact_set_error"].eq(0).sum()
        )
    })

profile = pd.DataFrame(profiles)

check(
    "Development slot count",
    profile["development_records"].sum() == 2573
)

save_csv(
    T / "00_development_input_profiles.csv",
    profile
)

# 6. Phase 5 authorization contract

authorization = {
    "research_name": "DSHC",
    "phase": 5,
    "research_question": "RQ1",
    "classifier": "B02",
    "primary_defect": "non_conformance",
    "secondary_defect": "non_singularity",
    "exploratory_defect": "ambiguity_cue_present",
    "primary_outcome": "child_exact_set_error",
    "primary_estimand": "Adjusted marginal risk difference",
    "association_is_causal": False,
    "development_implementation_allowed": True,
    "gold_defects_allowed_for_association_analysis": True,
    "gold_defects_allowed_as_operational_inputs": False,
    "pooling_development_slots_as_independent_records": False,
    "formal_hypothesis_testing_allowed": False,
    "reserved_calibration_access_allowed": False,
    "outer_test_access_allowed": False,
    "frozen_artifact_modification_allowed": False
}

save_json(
    WORK / "configs/00_phase5_authorization.json",
    authorization
)

# 7. Final preservation

for relative, expected in VERIFIED.items():
    assert sha256(ROOT / relative) == expected

for artifact in release["artifacts"]:

    assert sha256(
        FREEZE / artifact["path"]
    ) == artifact["sha256"]

check(
    "Frozen release manifest preserved",
    sha256(release_path) == release_hash
)

check("Inherited artifacts preserved", True)

save_csv(
    T / "00_workspace_validation_checks.csv",
    CHECKS
)

# 8. Final manifest

manifest = {
    "research_name": "DSHC",
    "phase": 5,
    "script": "00",
    "created_at": datetime.now(timezone.utc).isoformat(),
    "phase4_scripts_verified": len(required),
    "verified_inherited_artifacts": len(VERIFIED),
    "frozen_artifacts_verified": 422,
    "frozen_release_manifest_sha256": release_hash,
    "frozen_inventory_sha256": release["inventory_sha256"],
    "source_dataset_sha256": release["source_dataset_sha256"],
    "development_oof_slots": 2573,
    "validation_checks": len(CHECKS),
    "all_validation_checks_passed": True,
    "phase5_workspace_initialized": True,
    "association_dataset_constructed": False,
    "association_models_fitted": False,
    "empirical_hypotheses_tested": False,
    "outer_test_execution_authorized": False,
    "reserved_calibration_access_authorized": False,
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
    V / "00_phase5_workspace_manifest.json",
    manifest
)

# 9. Compact terminal summary

summary = f"""
========================================================================
00 | FINAL PHASE 5 WORKSPACE SUMMARY
========================================================================
Phase 4 scripts verified      : {len(required)}
Inherited artifacts verified  : {len(VERIFIED)}
Frozen artifacts verified     : 422
Development OOF slots         : 2573
Validation checks             : {len(CHECKS)}
Failed validation checks      : 0

RESEARCH STATUS
Phase 4 scientific closure    : APPROVED
Phase 5 workspace             : INITIALIZED
Primary classifier            : B02
Primary defect                : NON-CONFORMANCE
Association dataset           : PENDING
Association model fitting     : NOT STARTED
Formal hypothesis testing     : BLOCKED
Reserved calibration access   : BLOCKED
Outer test access             : BLOCKED
Frozen artifacts modified     : NO
"""

print(summary)

(
    OUT / "reports/00_workspace_initialization_report.txt"
).write_text(summary)
