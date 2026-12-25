import hashlib
import json

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path.cwd()

WORK = ROOT / "experiments/robustness"

TABLES = WORK / "outputs/tables"
VALIDATED = WORK / "outputs/validated"
REPORTS = WORK / "outputs/reports"

FREEZE = (
    ROOT /
    "dataset/preparation/outputs/frozen/DSHC_v1"
)

REPORTS.mkdir(parents=True, exist_ok=True)

CONFIGURATIONS = [
    "B02",
    "R-B01",
    "R-B02",
    "R-B03"
]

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


def verify_manifest(prefix):

    matches = list(
        VALIDATED.glob(f"{prefix}*manifest.json")
    )

    check(
        f"Unique prerequisite manifest: {prefix}",
        len(matches) == 1
    )

    manifest = json.loads(
        matches[0].read_text()
    )

    check(
        f"Prerequisite validation: {prefix}",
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

    paths = []

    for item in artifacts:

        path = ROOT / item["path"]

        check(
            f"Inherited artifact exists: {item['path']}",
            path.is_file()
        )

        check(
            f"Inherited checksum: {item['path']}",
            sha256(path) == item["sha256"]
        )

        VERIFIED[relative(path)] = item["sha256"]

        paths.append(path)

    return manifest, paths


def registered_csv(filename):

    path = TABLES / filename

    check(
        f"Registered source: {filename}",
        relative(path) in VERIFIED
    )

    return pd.read_csv(path)


# ============================================================
# 1. INHERITED ARTIFACT VERIFICATION
# ============================================================

print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 8 | ABLATION AND ROBUSTNESS EVALUATION")
print("10 | INTEGRATED ROBUSTNESS FINDINGS")
print("=" * 72)

manifests = {}
artifact_paths = {}

for prefix in [

    "03E_",
    "06A_",
    "07A_",
    "08A_",
    "09_",
    "09A_"

]:

    manifest, paths = verify_manifest(prefix)

    manifests[prefix] = manifest

    artifact_paths[prefix] = paths


# ============================================================
# 2. FROZEN RELEASE VERIFICATION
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
        f"Frozen checksum: {item['path']}",
        path.is_file()
        and sha256(path) == item["sha256"]
    )

    FROZEN_HASHES[path] = item["sha256"]


# ============================================================
# 3. RECOVER CLASSIFICATION RESULTS
# ============================================================

required_columns = [

    "configuration",

    "mean_child_micro_f1",

    "mean_child_macro_f1",

    "mean_child_recall",

    "mean_empty_child_rate"

]

classification_candidates = []

for path in artifact_paths["03E_"]:

    if path.suffix != ".csv":
        continue

    frame = pd.read_csv(path)

    if (

        set(required_columns) <= set(frame.columns)

        and len(frame) == 4

        and set(frame["configuration"])
        == set(CONFIGURATIONS)

    ):

        classification_candidates.append(
            (path, frame)
        )

check(
    "Registered classification summary recovered",
    len(classification_candidates) >= 1
)

classification_path, classification = (
    classification_candidates[0]
)

classification = classification[
    required_columns
].copy()

# If multiple summaries exist, require numerical agreement.

for _, candidate in classification_candidates[1:]:

    a = classification.sort_values(
        "configuration"
    ).reset_index(drop=True)

    b = candidate[
        required_columns
    ].sort_values(
        "configuration"
    ).reset_index(drop=True)

    check(
        "Classification summaries reconciled",
        a["configuration"].equals(
            b["configuration"]
        )
        and np.allclose(
            a[required_columns[1:]],
            b[required_columns[1:]],
            atol=1e-10,
            rtol=1e-10
        )
    )

print(
    "Classification source:",
    relative(classification_path)
)


# ============================================================
# 4. RECOVER DOWNSTREAM RESULTS
# ============================================================

coverage = registered_csv(
    "09_policy_coverage_summary.csv"
)

error = registered_csv(
    "07A_error_estimator_robustness_summary.csv"
)

action = registered_csv(
    "08A_action_risk_robustness_summary.csv"
)

risk = registered_csv(
    "09A_aggregate_risk_coverage.csv"
)

for name, frame in [

    ("classification", classification),

    ("coverage", coverage),

    ("error", error),

    ("action", action),

    ("risk", risk)

]:

    check(
        f"{name}: complete configurations",
        set(frame["configuration"])
        == set(CONFIGURATIONS)
    )

check(
    "Action diagnostic summaries",
    len(action) == 8
)

check(
    "Aggregate coverage diagnostic summaries",
    len(risk) == 40
)

check(
    "Action-risk models reproduced",
    manifests["08A_"][
        "original_B02_models_reproduced"
    ] == 12
)

check(
    "Retrospective diagnostics completed",
    manifests["09A_"][
        "retrospective_diagnostics_completed"
    ] is True
)

check(
    "Independent evaluation not performed",
    manifests["09A_"][
        "independent_evaluation_performed"
    ] is False
)

check(
    "Formal hypothesis testing not performed",
    manifests["09A_"][
        "formal_hypothesis_testing_performed"
    ] is False
)


# ============================================================
# 5. INTEGRATE MAIN EXPERIMENTAL FINDINGS
# ============================================================

summary = classification.merge(

    coverage[
        [
            "configuration",
            "automated_eligible",
            "pooled_maximum_coverage",
            "common_coverage_ceiling",
            "feasible_80_folds"
        ]
    ],

    on="configuration",

    validate="one_to_one"

)

summary = summary.merge(

    error[
        [
            "configuration",
            "mean_defect_coefficient",
            "mean_absolute_score_change",
            "mean_spearman_correlation"
        ]
    ].rename(columns={

        "mean_defect_coefficient":
            "error_defect_coefficient",

        "mean_absolute_score_change":
            "error_mean_score_change",

        "mean_spearman_correlation":
            "error_score_spearman"

    }),

    on="configuration",

    validate="one_to_one"

)

for action_name in ["FINE", "PARENT"]:

    rows = action.loc[
        action["action"].eq(action_name)
    ][
        [
            "configuration",
            "mean_defect_coefficient",
            "mean_absolute_risk_change",
            "mean_spearman",
            "mean_ranking_overlap"
        ]
    ].copy()

    prefix = action_name.lower()

    rows = rows.rename(columns={

        name: f"{prefix}_{name}"

        for name in rows.columns

        if name != "configuration"

    })

    summary = summary.merge(

        rows,

        on="configuration",

        validate="one_to_one"

    )


# Risk results at common 20% and primary 80% coverage.

for coverage_level in [0.2, 0.8]:

    rows = risk.loc[
        np.isclose(
            risk["coverage_target"],
            coverage_level
        )
    ][
        [
            "configuration",
            "feasible_folds",
            "S04_risk",
            "S05_risk",
            "risk_difference_S05_minus_S04"
        ]
    ].copy()

    prefix = f"coverage_{int(coverage_level * 100)}"

    rows = rows.rename(columns={

        name: f"{prefix}_{name}"

        for name in rows.columns

        if name != "configuration"

    })

    summary = summary.merge(

        rows,

        on="configuration",

        validate="one_to_one"

    )

summary = summary.set_index(
    "configuration"
).reindex(
    CONFIGURATIONS
).reset_index()

check(
    "Integrated robustness configurations",
    len(summary) == 4
)

reference = summary.loc[
    summary["configuration"].eq("B02")
].iloc[0]

summary["micro_f1_change_vs_B02"] = (

    summary["mean_child_micro_f1"]

    - reference["mean_child_micro_f1"]

)

summary["coverage_change_vs_B02"] = (

    summary["pooled_maximum_coverage"]

    - reference["pooled_maximum_coverage"]

)

summary["evaluation_role"] = (
    "DEVELOPMENT_ROBUSTNESS_ONLY"
)

summary["confirmatory_evidence"] = False


# ============================================================
# 6. RECONCILE SCIENTIFIC FINDINGS
# ============================================================

check(
    "Original classifier primary coverage infeasible",
    reference["feasible_80_folds"] == 0
)

strong = summary.loc[
    summary["configuration"].isin(
        ["R-B02", "R-B03"]
    )
]

check(
    "Nested-threshold coverage feasible in all folds",
    strong["feasible_80_folds"].eq(3).all()
)

check(
    "Expected threshold robustness improvement",
    (
        strong["mean_child_micro_f1"]
        > reference["mean_child_micro_f1"]
    ).all()
)

check(
    "Common 20% coverage available",
    summary[
        "coverage_20_feasible_folds"
    ].eq(3).all()
)

check(
    "Primary infeasible risks undefined",
    summary.loc[
        summary["feasible_80_folds"].eq(0),
        [
            "coverage_80_S04_risk",
            "coverage_80_S05_risk"
        ]
    ].isna().all().all()
)

difference_20 = summary[
    "coverage_20_risk_difference_S05_minus_S04"
]

difference_80 = strong[
    "coverage_80_risk_difference_S05_minus_S04"
]

check(
    "Mixed common-coverage policy findings preserved",
    (difference_20 < 0).any()
    and (difference_20 > 0).any()
)

check(
    "Observed feasible primary differences valid",
    np.isfinite(difference_80).all()
)

findings = [

    {
        "finding_id": "RF01",
        "finding":
            "Class weighting improves child classification "
            "relative to B02 on development OOF predictions.",
        "evidence":
            "Matched R-B01 versus B02 comparison.",
        "status": "DEVELOPMENT_SUPPORTED"
    },

    {
        "finding_id": "RF02",
        "finding":
            "Nested threshold selection substantially increases "
            "classification coverage feasibility.",
        "evidence":
            "R-B02 and R-B03 support 80% coverage in all folds.",
        "status": "DEVELOPMENT_SUPPORTED"
    },

    {
        "finding_id": "RF03",
        "finding":
            "Original B02 cannot satisfy the registered "
            "80% development coverage target.",
        "evidence":
            "Zero feasible development folds.",
        "status": "DEVELOPMENT_SUPPORTED"
    },

    {
        "finding_id": "RF04",
        "finding":
            "Adding predicted defect probability produces "
            "small fitted error-score changes.",
        "evidence":
            "Matched E03/E04 diagnostic comparisons.",
        "status": "IN_SAMPLE_DIAGNOSTIC"
    },

    {
        "finding_id": "RF05",
        "finding":
            "Conventional and defect-informed action-risk "
            "rankings remain highly correlated.",
        "evidence":
            "Matched AR01/AR03 and AR02/AR04 comparisons.",
        "status": "IN_SAMPLE_DIAGNOSTIC"
    },

    {
        "finding_id": "RF06",
        "finding":
            "Defect-informed policy effects are mixed "
            "at common 20% coverage.",
        "evidence":
            "Both positive and negative S05-S04 risk differences.",
        "status": "IN_SAMPLE_DIAGNOSTIC"
    },

    {
        "finding_id": "RF07",
        "finding":
            "S05 has marginally lower observed risk at 80% "
            "coverage for both nested-threshold configurations.",
        "evidence":
            "Matched retrospective R-B02 and R-B03 comparisons.",
        "status": "IN_SAMPLE_DIAGNOSTIC"
    },

    {
        "finding_id": "RF08",
        "finding":
            "Independent benefit from defect information "
            "has not been established.",
        "evidence":
            "Reserved calibration and outer test partitions "
            "remain unopened.",
        "status": "UNRESOLVED"
    }

]

check(
    "RF01 evidence verified",
    summary.loc[
        summary["configuration"].eq("R-B01"),
        "mean_child_micro_f1"
    ].iloc[0] > reference["mean_child_micro_f1"]
)

check(
    "RF07 evidence verified",
    (difference_80 < 0).all()
)


# ============================================================
# 7. LIMITATIONS REGISTER
# ============================================================

limitations = [

    {
        "limitation_id": "RL01",
        "issue":
            "Action-risk and error estimators evaluated "
            "on their own fitting populations.",
        "severity": "HIGH",
        "required_handling":
            "Separate independent evaluation before inference."
    },

    {
        "limitation_id": "RL02",
        "issue":
            "Original B02 cannot achieve 80% development coverage.",
        "severity": "HIGH",
        "required_handling":
            "Preserve primary target and report infeasibility."
    },

    {
        "limitation_id": "RL03",
        "issue":
            "Stronger classifier variants were investigated "
            "after observing baseline development weaknesses.",
        "severity": "HIGH",
        "required_handling":
            "Treat variants as exploratory robustness analyses."
    },

    {
        "limitation_id": "RL04",
        "issue":
            "Defect-informed improvements are small and mixed.",
        "severity": "HIGH",
        "required_handling":
            "Preserve unfavorable findings and avoid "
            "claims of consistent superiority."
    },

    {
        "limitation_id": "RL05",
        "issue":
            "Hierarchical decision loss is a custom metric.",
        "severity": "MEDIUM",
        "required_handling":
            "Report its definition, standard hierarchical metrics "
            "and backoff sensitivity separately."
    },

    {
        "limitation_id": "RL06",
        "issue":
            "Full transformer experiments remain deferred.",
        "severity": "MEDIUM",
        "required_handling":
            "Limit conclusions to evaluated classifier families."
    },

    {
        "limitation_id": "RL07",
        "issue":
            "Development OOF slots include repeated requirements "
            "across outer folds.",
        "severity": "HIGH",
        "required_handling":
            "Do not treat pooled development slots as "
            "independent observations."
    },

    {
        "limitation_id": "RL08",
        "issue":
            "Alternative annotation populations and secondary "
            "selective policies require final reconciliation.",
        "severity": "HIGH",
        "required_handling":
            "Complete registered sensitivity and integration "
            "requirements before final execution."
    },

    {
        "limitation_id": "RL09",
        "issue":
            "Primary adjusted association models encountered "
            "structural separation in Phase 5.",
        "severity": "HIGH",
        "required_handling":
            "Preserve the registered primary specification "
            "and explicitly report non-estimability if it persists."
    }

]


# ============================================================
# 8. RESEARCH READINESS REGISTER
# ============================================================

readiness = [

    {
        "component": "Traditional classifier robustness",
        "status": "COMPLETED"
    },

    {
        "component": "Threshold-aware feature reconstruction",
        "status": "COMPLETED"
    },

    {
        "component": "Robustness error estimators",
        "status": "COMPLETED"
    },

    {
        "component": "Robustness action-risk estimators",
        "status": "COMPLETED"
    },

    {
        "component": "Retrospective policy diagnostics",
        "status": "COMPLETED"
    },

    {
        "component": "Full transformer extension",
        "status": "DEFERRED"
    },

    {
        "component": "Independent evaluation integration",
        "status": "PENDING"
    },

    {
        "component": "Registered sensitivity integration",
        "status": "PENDING"
    },

    {
        "component": "Primary H1/H2/H3 testing",
        "status": "BLOCKED"
    },

    {
        "component": "Phase 8 scientific closure",
        "status": "PENDING_REVIEW"
    }

]


# ============================================================
# 9. SAVE INTEGRATED ARTIFACTS
# ============================================================

save_csv(

    summary,

    TABLES /
    "10_integrated_robustness_results.csv"

)

save_csv(

    findings,

    TABLES /
    "10_robustness_findings_register.csv"

)

save_csv(

    limitations,

    TABLES /
    "10_robustness_limitation_register.csv"

)

save_csv(

    readiness,

    TABLES /
    "10_robustness_readiness_register.csv"

)

report = [

    "# DSHC Phase 8: Integrated Robustness Findings",

    "",

    "## Evidence scope",

    "",

    "Development-only classifier robustness and retrospective "
    "in-sample downstream diagnostics.",

    "",

    "## Main findings",

    ""

]

for finding in findings:

    report.append(

        f"- **{finding['finding_id']}**: "
        f"{finding['finding']} "
        f"({finding['status']})"

    )

report.extend([

    "",

    "## Limitations",

    ""

])

for limitation in limitations:

    report.append(

        f"- {limitation['issue']} "
        f"{limitation['required_handling']}"

    )

report.extend([

    "",

    "## Scientific conclusion",

    "",

    "Threshold selection addresses much of the development "
    "coverage bottleneck. However, an independent advantage "
    "from defect-informed error or action-risk estimation "
    "has not been established.",

    "",

    "The original classifier, primary hypotheses, "
    "S04/S05 comparison and 80% coverage target "
    "remain unchanged.",

    "",

    "Formal hypothesis testing and reserved partition "
    "access remain blocked."

])

report_path = (
    REPORTS /
    "10_integrated_robustness_findings.md"
)

report_path.write_text(
    "\n".join(report) + "\n"
)

SAVED.append(report_path)


# ============================================================
# 10. FINAL INTEGRITY VALIDATION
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

check(
    "Frozen manifest preserved",
    sha256(release_path) == release_hash
)

save_csv(

    CHECKS,

    TABLES /
    "10_integrated_robustness_validation_checks.csv"

)

save_json({

    "script": "10_integrated_robustness_findings",

    "all_validation_checks_passed": True,

    "integrated_findings_completed": True,

    "classifier_configurations": 4,

    "findings_registered": len(findings),

    "limitations_registered": len(limitations),

    "readiness_components": len(readiness),

    "phase8_scientific_closure_approved": False,

    "primary_classifier": "B02",

    "primary_selective_comparison": [
        "S04", "S05"
    ],

    "primary_coverage": 0.8,

    "primary_hypotheses_tested": False,

    "independent_evaluation_performed": False,

    "additional_model_training_performed": False,

    "reserved_calibration_access_authorized": False,

    "outer_test_access_authorized": False,

    "frozen_artifacts_verified": 422,

    "frozen_artifacts_modified": False,

    "validation_checks": len(CHECKS),

    "exported_artifacts": [

        {
            "path": relative(path),
            "sha256": sha256(path)
        }

        for path in SAVED

    ]

}, VALIDATED /
   "10_integrated_robustness_manifest.json")


# ============================================================
# 11. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 72)
print("10 | FINAL INTEGRATED ROBUSTNESS SUMMARY")
print("=" * 72)

print(
    f"Inherited artifacts verified : {len(VERIFIED)}"
)

print("Frozen artifacts verified    : 422")
print("Classifier configurations    : 4")

print(
    f"Scientific findings          : {len(findings)}"
)

print(
    f"Research limitations         : {len(limitations)}"
)

print(
    f"Readiness components         : {len(readiness)}"
)

print(
    f"Validation checks            : {len(CHECKS)}"
)

print("Failed validation checks     : 0")

print("\nINTEGRATED PERFORMANCE RESULTS")

print(

    summary[
        [
            "configuration",
            "mean_child_micro_f1",
            "mean_child_macro_f1",
            "pooled_maximum_coverage",
            "coverage_80_risk_difference_S05_minus_S04"
        ]
    ].round(6).to_string(index=False)

)

print("\nRESEARCH STATUS")

print("Robustness findings           : CONSOLIDATED")
print("Negative findings             : PRESERVED")
print("Coverage bottleneck           : DEVELOPMENT QUANTIFIED")
print("Independent defect benefit    : NOT ESTABLISHED")
print("Additional model training     : NO")
print("Phase 8 scientific closure    : PENDING REVIEW")
print("Primary classifier            : B02 PRESERVED")
print("Primary comparison            : S04 VS S05 PRESERVED")
print("Primary coverage              : 80% PRESERVED")
print("Primary hypotheses H1/H2/H3    : UNTESTED")
print("Formal hypothesis testing     : BLOCKED")
print("Reserved calibration access    : BLOCKED")
print("Outer test access              : BLOCKED")
print("Frozen artifacts modified      : NO")

print("\n" + "=" * 72)
print("10 | INTEGRATED ROBUSTNESS FINDINGS COMPLETED")
print("=" * 72)
