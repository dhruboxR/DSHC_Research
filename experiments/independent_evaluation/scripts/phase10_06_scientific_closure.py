from pathlib import Path
import argparse
import hashlib
import json

import pandas as pd


WORK = Path("experiments/independent_evaluation")
CONFIGS = WORK / "configs"
VALIDATED = WORK / "outputs/validated"
TABLES = WORK / "outputs/tables"

FREEZE = Path("dataset/preparation/outputs/frozen/DSHC_v1")
RELEASE = FREEZE / "DSHC_v1_release_manifest.json"

INTEGRATED = VALIDATED / "phase10_04_integrated_findings_manifest.json"
PUBLICATION = VALIDATED / "phase10_05_publication_manifest.json"

EXPECTED_INTEGRATED = (
    "c1dde191bc8ec381513fe7365b9efc41f"
    "ab7372236f93faa8103e825d30921ec"
)

EXPECTED_PUBLICATION = (
    "2a808ad8cd396ab4ba0f1485592b8322a"
    "f5cd6f77222a4eeb756c0089edbf74d"
)

REVIEW = VALIDATED / "phase10_06_closure_review.json"
CLOSURE = VALIDATED / "phase10_06_scientific_closure_manifest.json"

CHECKS = []
VERIFIED = {}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def check(name, condition):

    passed = bool(condition)

    CHECKS.append({
        "check": name,
        "passed": passed
    })

    if not passed:
        raise RuntimeError(name)


def verify(path, digest):

    path = Path(path)

    check(
        f"Artifact verified: {path}",
        path.is_file()
        and sha256(path) == digest
    )

    VERIFIED[str(path)] = digest


def verify_manifest(path, expected):

    verify(path, expected)

    manifest = read_json(path)

    for name, digest in manifest["source_artifacts"].items():

        verify(name, digest)

    for item in manifest["exported_artifacts"]:

        verify(item["path"], item["sha256"])

    return manifest


def save_registered(path, content):

    if path.exists():

        check(
            f"Existing registered artifact unchanged: {path}",
            path.read_text() == content
        )

    else:

        with path.open("x") as handle:
            handle.write(content)


parser = argparse.ArgumentParser()

parser.add_argument(
    "--approve-closure",
    action="store_true"
)

args = parser.parse_args()

print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 10 | INDEPENDENT EMPIRICAL EVALUATION")
print("06 | FINAL SCIENTIFIC CLOSURE")
print("=" * 72)

# 1. Verify frozen release.

auth = read_json(
    CONFIGS / "11_test_execution_authorization.json"
)

verify(RELEASE, auth["frozen_release_sha256"])

release = read_json(RELEASE)

check(
    "Frozen release preserved",
    release["release_id"] == "DSHC_v1"
    and release["dataset_frozen"] is True
    and len(release["artifacts"]) == 422
)

for item in release["artifacts"]:

    verify(
        FREEZE / item["path"],
        item["sha256"]
    )

# 2. Verify empirical and publication artifacts.

integrated = verify_manifest(
    INTEGRATED,
    EXPECTED_INTEGRATED
)

publication = verify_manifest(
    PUBLICATION,
    EXPECTED_PUBLICATION
)

check(
    "Complete empirical population",
    integrated["records"] == 1726
    and integrated["components"] == 75
)

check(
    "Integrated scientific findings",
    integrated["scientific_findings"] == 8
    and integrated["limitations"] == 14
)

check(
    "Publication artifact count",
    len(publication["exported_artifacts"]) == 19
)

check(
    "Publication figure and table counts",
    publication["figures"] == 7
    and publication["png_files"] == 7
    and publication["pdf_files"] == 7
    and publication["publication_tables"] == 5
)

for item in publication["exported_artifacts"]:

    path = Path(item["path"])

    if path.suffix == ".png":

        check(
            f"PNG format: {path.name}",
            path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        )

    elif path.suffix == ".pdf":

        check(
            f"PDF format: {path.name}",
            path.read_bytes()[:5] == b"%PDF-"
        )

# 3. Preserve primary scientific decisions.

primary = pd.read_csv(
    TABLES / "phase10_02B_empirical_primary_inference.csv"
).set_index("hypothesis")

check(
    "H1 original undefined result preserved",
    primary.loc["H1", "model_status"]
    == "QUASI_COMPLETE_SEPARATION"
    and pd.isna(primary.loc["H1", "point_estimate"])
)

check(
    "H2 original decision preserved",
    primary.loc["H2", "primary_decision"]
    == "REGISTERED_SUCCESS_CRITERIA_NOT_MET"
    and primary.loc["H2", "valid_replicates"] == 10000
)

check(
    "H3 original infeasible result preserved",
    primary.loc["H3", "model_status"]
    == "PRIMARY_COVERAGE_INFEASIBLE"
    and pd.isna(primary.loc["H3", "point_estimate"])
)

check(
    "Deferred analyses documented",
    integrated["deferred_extensions"]
    == ["SA05", "SA09", "SA11", "SA12"]
)

# 4. Create compact research documentation.

readme = """# DSHC: Independent Empirical Evaluation

## Research objective

Investigate whether predicted requirement defects contribute
incremental information to hierarchical classification error
prediction and selective automated decision-making.

## Evaluation design

- Dataset: PROMISE++
- Held-out population: 1,726 product-quality requirements
- Projects: 82
- Leakage components: 75
- Taxonomy: 9 parent and 40 child labels
- Project- and leakage-component-disjoint outer evaluation
- Three outer folds with reserved calibration
- 10,000-replicate paired component bootstrap
- Primary models and thresholds fixed before outer-test execution

## Results

| Primary hypothesis | Empirical result | Conclusion |
|---|---|---|
| H1: Adjusted defect-error association | Quasi-complete separation | Not estimable |
| H2: Incremental AP gain | -0.000534 | Practical improvement not supported |
| H3: Hierarchical risk reduction at 80% coverage | Infeasible in all folds | Not estimable |

The H2 multiplicity-adjusted confidence interval was
[-0.001442, 0.000200], below the registered practical
improvement target of 0.03.

### Hierarchical classification

| Metric | Parent | Child |
|---|---:|---:|
| Micro-F1 | 0.4829 | 0.2937 |
| Macro-F1 | 0.2376 | 0.0592 |
| Precision | 0.8370 | 0.7591 |
| Recall | 0.3394 | 0.1821 |

![Hierarchical classification](outputs/figures/phase10_05_01_hierarchical_classification.png)

### Error prediction

Conventional error prediction achieved 0.976805 AP,
compared with 0.976271 for the defect-informed estimator.
The incremental benefit was not supported across the primary,
equal-component and evaluation subset analyses.

![Primary H2 inference](outputs/figures/phase10_05_03_primary_H2_inference.png)

### Coverage limitation

Pooled automation eligibility was 43.34%, with a common
fold-specific ceiling of 35.59%. The primary 80% coverage
target was infeasible.

![Automation coverage ceiling](outputs/figures/phase10_05_02_coverage_ceiling.png)

### Exploratory association

Unadjusted defect-error risk difference was +7.88 percentage
points. Penalized adjusted estimates ranged from +4.48 to
+4.62 percentage points. These exploratory estimates do not
replace the undefined primary H1 result.

All 21 requirements with a training-absent gold label
were classified incorrectly.

## Additional figures

- [Error detection and recalibration](outputs/figures/phase10_05_04_error_detection_calibration.pdf)
- [Selective risk and threshold transfer](outputs/figures/phase10_05_05_selective_risk_threshold_transfer.pdf)
- [Exploratory association and label support](outputs/figures/phase10_05_06_association_label_support.pdf)
- [H2 robustness](outputs/figures/phase10_05_07_H2_robustness.pdf)

## Main conclusion

The evaluated DSHC configuration did not demonstrate a
practically meaningful incremental error prediction benefit.
Exploratory defect-error associations do not establish
confirmatory evidence or improved selective performance.

## Limitations

This is a single-corpus evaluation with annotation-version
limitations, sparse child labels, structural separation and
restricted automation eligibility. Empirical calibration
provides no formal risk guarantee. Four training-dependent
sensitivity extensions were explicitly deferred.

## Artifacts

- `scripts/`: Registered experimental and evaluation scripts
- `configs/`: Scientific contracts and authorization records
- `outputs/tables/`: Complete empirical and publication tables
- `outputs/figures/`: Seven figures in PNG and vector PDF formats
- `outputs/validated/`: Checksum-controlled result manifests

Empirical evaluation completed. Original primary
specifications and negative findings preserved.
"""

readme_path = WORK / "README_phase10.md"

save_registered(readme_path, readme)

# 5. Register closure readiness.

review = {
    "research_name": "DSHC",
    "status": "READY_FOR_SCIENTIFIC_CLOSURE",
    "records": 1726,
    "leakage_components": 75,
    "primary_results": {
        "H1": "NOT_ESTIMABLE",
        "H2": "PRACTICAL_EFFECT_NOT_SUPPORTED",
        "H3": "PRIMARY_COVERAGE_INFEASIBLE"
    },
    "integrated_manifest_sha256": sha256(INTEGRATED),
    "publication_manifest_sha256": sha256(PUBLICATION),
    "readme_sha256": sha256(readme_path),
    "closure_script_sha256": sha256(__file__),
    "verified_artifacts": VERIFIED,
    "scientific_findings": 8,
    "limitations": 14,
    "publication_figures": 7,
    "publication_tables": 5,
    "deferred_extensions": ["SA05", "SA09", "SA11", "SA12"],
    "additional_predictive_training": False,
    "primary_specifications_changed": False,
    "empirical_evaluation_completed": True
}

if args.approve_closure:

    check(
        "Prior closure review exists",
        REVIEW.is_file()
    )

save_registered(
    REVIEW,
    json.dumps(review, indent=2, sort_keys=True)
)

if args.approve_closure:

    closure = {
        **review,
        "status": "SCIENTIFICALLY_CLOSED",
        "researcher_explicit_approval": True,
        "researcher_figure_review_confirmed": True,
        "closure_review_sha256": sha256(REVIEW),
        "next_phase": "RESEARCH_PAPER_PREPARATION"
    }

    save_registered(
        CLOSURE,
        json.dumps(closure, indent=2, sort_keys=True)
    )

pd.DataFrame(CHECKS).to_csv(
    VALIDATED / "phase10_06_closure_validation_checks.csv",
    index=False
)

print("\n" + "=" * 72)
print("06 | FINAL SCIENTIFIC CLOSURE SUMMARY")
print("=" * 72)

print("Frozen artifacts verified    : 422")
print(f"Unique artifact paths verified: {len(VERIFIED)}")
print("Held-out requirements        : 1726")
print("Leakage components           : 75")
print("Primary hypothesis decisions : 3")
print("Integrated scientific findings: 8")
print("Research limitations         : 14")
print("Publication figures          : 7")
print("Publication tables           : 5")
print("Deferred sensitivity studies : 4")
print(f"Validation checks            : {len(CHECKS)}")
print("Failed validation checks     : 0")

print("\nRESEARCH STATUS")
print("Empirical evaluation          : COMPLETED")
print("Negative findings             : PRESERVED")
print("Publication artifact integrity: PASS")
print("Phase 10 README               : GENERATED")
print("Additional predictive training: NO")

print(
    "Scientific closure            : "
    + ("APPROVED" if args.approve_closure else "PENDING APPROVAL")
)

print("Frozen artifacts modified     : NO")

if args.approve_closure:

    print("\nFINAL SCIENTIFIC CLOSURE CHECKSUM")
    print(sha256(CLOSURE))
    print("\nNEXT PHASE: RESEARCH PAPER PREPARATION")

print("\n" + "=" * 72)
print("06 | SCIENTIFIC CLOSURE REVIEW COMPLETED")
print("=" * 72)
