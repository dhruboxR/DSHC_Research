from pathlib import Path
from datetime import datetime, timezone

import argparse
import hashlib
import json
import re

import pandas as pd


ROOT = Path.cwd()

EXT = ROOT / "experiments/research_extension"

V = EXT / "outputs/validated"
T = EXT / "outputs/tables"
R = EXT / "outputs/reports"

CLOSURE = V / "11_extended_scientific_closure_manifest.json"

ORIGINAL_CLOSURE = (
    ROOT / "experiments/independent_evaluation/"
    "outputs/validated/"
    "phase10_06_scientific_closure_manifest.json"
)

ORIGINAL_HASH = (
    "2968afebc1fc318c4548d101d42b08ccb3bdffc7a6bae5338d262a3a16699e12"
)

OLD_05B = (
    "999acf31a634db1c40aa06037bbab6b56347c9144513d675db6c23dd952f43b4"
)

CURRENT_05B = (
    "587ce875e41763e177663b45b0e239bca3f3c71568b2430e46eab962e51f74fd"
)

EXPECTED = {
    "01": "6810213b9d0127fe2484f2451adb4a0b15d96733559654e8f677c30f7cf2b564",
    "02": "84c8f665707e51d200ae037ef718fa4f83a55ca86779ccd672c4e946eb38ac66",
    "03": "adec8d2f904cbf6197070918a9c4dd04cd8da2bf58922610f4221367662976ff",
    "04": "e399d1d76cf14562117759cb2e410a077e97416193e617f8be73c62d11d09cc1",

    "05A": "add12d8cdb3bde8e08640d37982f9bfbd40be2e1b322c29e7d53cd1012e57cf4",
    "05B": CURRENT_05B,
    "05C": "977191e3345a5916dad2ebb7ac35c2c37049a655c277174f241514370c1fef2d",

    "06A": "5cd9814a25d9e3aebb5fc441cef3e57ca1e6be80a6c38f3a460adb9861a728fe",
    "06B": "f31ae5070afc8b37e488fc73585add0fb4e838d44941031459c744b0d3437a76",
    "06CA": "6fed0cc76ce77b103d2f55bf013b5ae0cf72a91812fb76790ecceefa9715ca78",
    "06C": "012023f1ddc27c7f7ee73d737c042867bd148de2dfc0ad751ccf3d5d783a56bb",
    "06D": "d2f08b7484f063eb9e84e169b22abee245ee2902a7dfacce1f5adfc55a9cbeb5",
    "06E": "68498f6f3a384c77b580dd7981da3189e9648fb751202eb0347795867f71b4ce",

    "07A": "07cf8ad2850cf93109aefbaf22143b1845c0387dcf5032b921e50b3f330605c9",
    "07B": "cf5875f01e36163e9498de48a3101fe9f30146f219e6909e080c0a2fd0b9d3b9",
    "07C": "c3acfca1a929a27d36448ce139e2ac135b1a65a59e40d1e0b8f577f7b86c2e80",
    "07D": "47c445e2d8980089c9a65d50711280e372c4c640ea8831eac4e44088d4de87f2",
    "07E": "7d552bb47c0ac36d5a68d9d0220017187840762a26d4d9942688980706a4453c",

    "08A": "81a7431472e6c3bd6ec8c63491158f69db7a567498d6e53294a36390650c5bd1",
    "08B": "1a85f8526601f05ebaa01918333edcc1c9cd710016c96435c29acce7457c7611",
    "08C": "d4dec176720b2f9d718bb03bec2d71b8dab20fdf4316ce717e56fa9596639637",
    "08D": "2bc9e24cd2a41a3367307e5294448c488a8c2251654c66bb3d766998c5c7c414",
    "08E": "41b3a6f682d04f8c4923d80fc2b478c5d8aace04c3a936389e43fba248063728",
    "08F": "928908659d7206cd62d1150a422a8d703d0b68257f328165c627ffd99d1f9e3e",

    "09": "51dfd02ce1107270c06aa5f84876a03899d4adfe3c45de339ca40cce96af8be3",
    "10": "7d81524883f849019317da06503a16e91f82775e731f2de4ed800d2731528efc"
}

CHECKS = []
VERIFIED = {}
HASH_CACHE = {}
RECONCILED = []
STAGES = []
SAVED = []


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


def relative(path):

    path = Path(path).resolve()

    try:
        return str(path.relative_to(ROOT))

    except ValueError:
        return str(path)


def sha256(path):

    path = Path(path).resolve()

    if path in HASH_CACHE:
        return HASH_CACHE[path]

    digest = hashlib.sha256()

    with path.open("rb") as handle:

        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    actual = digest.hexdigest()

    HASH_CACHE[path] = actual

    return actual


def read_json(path):

    return json.loads(
        Path(path).read_text(
            encoding="utf-8"
        )
    )


def valid_digest(value):

    return (
        isinstance(value, str)
        and re.fullmatch(
            r"[0-9a-fA-F]{64}",
            value
        ) is not None
    )


def verify(path, expected):

    path = Path(path).resolve()

    check(
        f"Valid registered checksum: {relative(path)}",
        valid_digest(expected)
    )

    check(
        f"Artifact exists: {relative(path)}",
        path.is_file()
    )

    actual = sha256(path)

    if actual != expected:

        print("\nCHECKSUM MISMATCH")
        print("Artifact:", relative(path))
        print("Expected:", expected)
        print("Actual:  ", actual)

    check(
        f"Artifact integrity: {relative(path)}",
        actual == expected
    )

    VERIFIED[relative(path)] = actual

    return path


def inventory_from(document):

    inventory = set()

    def walk(value):

        if isinstance(value, dict):

            if (
                isinstance(value.get("path"), str)
                and valid_digest(value.get("sha256"))
            ):

                inventory.add((
                    (
                        ROOT / value["path"]
                    ).resolve(),
                    value["sha256"]
                ))

            for key, item in value.items():

                if (
                    valid_digest(item)
                    and key.startswith(
                        ("experiments/", "dataset/", "/")
                    )
                ):

                    inventory.add((
                        (ROOT / key).resolve(),
                        item
                    ))

                elif isinstance(item, (dict, list)):

                    walk(item)

        elif isinstance(value, list):

            for item in value:
                walk(item)

    walk(document)

    return sorted(
        inventory,
        key=lambda item: (
            str(item[0]),
            item[1]
        )
    )


def save_csv(path, frame):

    with path.open(
        "x",
        encoding="utf-8"
    ) as handle:

        frame.to_csv(
            handle,
            index=False
        )

    SAVED.append(path)


def save_text(path, text):

    with path.open(
        "x",
        encoding="utf-8"
    ) as handle:

        handle.write(text)

    SAVED.append(path)


def save_json(path, document):

    with path.open(
        "x",
        encoding="utf-8"
    ) as handle:

        json.dump(
            document,
            handle,
            indent=2,
            allow_nan=False
        )

        handle.write("\n")

    SAVED.append(path)


def verified_table(filename):

    path = T / filename

    key = relative(path)

    check(
        f"Registered result table: {filename}",
        key in VERIFIED
    )

    verify(
        path,
        VERIFIED[key]
    )

    return pd.read_csv(path)


# ============================================================
# 2. EXECUTION AUTHORIZATION
# ============================================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--approve-closure",
    action="store_true"
)

args = parser.parse_args()

print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 11 | EXTENDED DSHC RESEARCH")
print("11 | FINAL EXTENDED SCIENTIFIC CLOSURE")
print("=" * 72)

check(
    "Explicit scientific closure approval",
    args.approve_closure
)

check(
    "Original research directory available",
    EXT.is_dir()
)

check(
    "Scientific closure not previously completed",
    not CLOSURE.exists()
)


# ============================================================
# 3. ORIGINAL PHASE 10 SCIENTIFIC CLOSURE
# ============================================================

verify(
    ORIGINAL_CLOSURE,
    ORIGINAL_HASH
)

original_document = read_json(
    ORIGINAL_CLOSURE
)

original_inventory = inventory_from(
    original_document
)

for path, digest in original_inventory:

    verify(
        path,
        digest
    )

print("Original Phase 10 closure: VERIFIED")

print(
    "Direct original closure artifact references:",
    len(original_inventory)
)


# ============================================================
# 4. RECOVER ALL EXTENSION STAGE RECORDS
# ============================================================

DOCUMENTS = {}
MANIFEST_PATHS = {}

for stage, expected in EXPECTED.items():

    check(
        f"Registered stage checksum: {stage}",
        valid_digest(expected)
    )

    candidates = [

        path

        for path in sorted(
            V.glob(f"{stage}_*.json")
        )

        if sha256(path) == expected
    ]

    if len(candidates) != 1:

        print("\nMANIFEST RECOVERY FAILURE")
        print("Stage:", stage)
        print("Expected checksum:", expected)

        for candidate in sorted(
            V.glob(f"{stage}_*.json")
        ):

            print(
                candidate.name,
                sha256(candidate)
            )

    check(
        f"Unique registered stage record: {stage}",
        len(candidates) == 1
    )

    path = verify(
        candidates[0],
        expected
    )

    MANIFEST_PATHS[stage] = path

    DOCUMENTS[stage] = read_json(path)

check(
    "All registered extension stages recovered",
    len(DOCUMENTS) == len(EXPECTED)
)

print(
    "Extension stage records recovered:",
    len(DOCUMENTS)
)


# ============================================================
# 5. HISTORICAL ARTIFACT RECONCILIATION
# ============================================================

refit_manifest = (
    V / "05B_final_classifier_refit_manifest.json"
).resolve()

verify(
    refit_manifest,
    CURRENT_05B
)

verify(
    V / "05B_classifier_prediction_lock.json",
    "bb19fdb9d578b15f7baf0ea2959264f312f9bb774763958c5148eebd98e08188"
)

verify(
    V / "06B_development_embedding_lock.json",
    "fdf384331380bccea3d784fc2baacb45c85470fb04032c10ddd742a7bced35ff"
)

verify(
    MANIFEST_PATHS["06CA"],
    EXPECTED["06CA"]
)

print("Historical reconciliation integrity: PASS")


# ============================================================
# 6. FINAL REGISTERED ARTIFACT VERIFICATION
# ============================================================

for stage, document in DOCUMENTS.items():

    if stage == "06CA":

        STAGES.append({
            "stage": stage,
            "manifest": relative(
                MANIFEST_PATHS[stage]
            ),
            "sha256": EXPECTED[stage],
            "verified_references": 0,
            "status": "RECONCILIATION_RECORD_VERIFIED"
        })

        continue

    inventory = inventory_from(document)

    check(
        f"Registered artifact references: {stage}",
        len(inventory) > 0
    )

    for path, digest in inventory:

        approved_historical_reference = (
            stage in {"05C", "06B"}
            and path == refit_manifest
            and digest == OLD_05B
        )

        if approved_historical_reference:

            verify(
                path,
                CURRENT_05B
            )

            RECONCILED.append({
                "source_stage": stage,
                "path": relative(path),
                "historical_sha256": OLD_05B,
                "current_sha256": CURRENT_05B,
                "reconciliation_sha256": EXPECTED["06CA"],
                "status": "RECONCILED"
            })

            continue

        verify(
            path,
            digest
        )

    STAGES.append({
        "stage": stage,
        "manifest": relative(
            MANIFEST_PATHS[stage]
        ),
        "sha256": EXPECTED[stage],
        "verified_references": len(inventory),
        "status": "VERIFIED"
    })

    print(
        f"Stage {stage} | "
        f"Artifact references={len(inventory)} | PASS"
    )

check(
    "Exactly two historical references reconciled",
    len(RECONCILED) == 2
)

check(
    "Only registered historical exceptions used",
    {
        row["source_stage"]
        for row in RECONCILED
    } == {"05C", "06B"}
)

print("Complete extension provenance: PASS")


# ============================================================
# 7. FINAL SCIENTIFIC READINESS GATES
# ============================================================

integrated = DOCUMENTS["09"]
publication = DOCUMENTS["10"]

required_integrated = {
    "heldout_requirements": 1726,
    "leakage_components": 75,
    "classifier_configurations": 8,
    "verified_extension_manifests": 10,
    "verified_result_tables": 57,
    "integrated_result_tables": 14,
    "integrated_scientific_findings": 14,
    "research_limitations": 16,
    "bootstrap_replicates": 10000,
    "coverage_80_feasible_configurations": 5,
    "practical_defect_risk_target_met_configurations": 0,
    "original_phase10_preserved": True,
    "original_primary_decisions_changed": False,
    "confirmatory_claims_authorized": False,
    "new_primary_classifier_selected": False,
    "additional_model_training_performed": False,
    "frozen_artifacts_modified": False,
    "failed_validation_checks": 0
}

for key, expected in required_integrated.items():

    check(
        f"Integrated scientific criterion: {key}",
        integrated.get(key) == expected
    )

required_publication = {
    "integrated_manifest_sha256": EXPECTED["09"],
    "publication_figures": 8,
    "png_files": 8,
    "pdf_files": 8,
    "publication_tables": 6,
    "publication_artifacts": 22,
    "png_resolution_dpi": 600,
    "original_phase10_preserved": True,
    "original_primary_decisions_changed": False,
    "additional_model_training_performed": False,
    "confirmatory_claims_authorized": False,
    "frozen_artifacts_modified": False,
    "failed_validation_checks": 0
}

for key, expected in required_publication.items():

    check(
        f"Publication criterion: {key}",
        publication.get(key) == expected
    )

primary = verified_table(
    "09_original_primary_decisions.csv"
)

findings = verified_table(
    "09_integrated_scientific_findings.csv"
)

limitations = verified_table(
    "09_research_limitations.csv"
)

classification = verified_table(
    "09_comparative_classifier_summary.csv"
)

selective = verified_table(
    "09_selective_coverage80_summary.csv"
)

check(
    "Three original hypothesis decisions",
    len(primary) == 3
    and set(primary["hypothesis"]) == {
        "H1", "H2", "H3"
    }
)

check(
    "Original scientific decisions unchanged",
    primary["phase11_decision"].eq(
        "UNCHANGED"
    ).all()
)

check(
    "Fourteen scientific findings available",
    len(findings) == 14
)

check(
    "Sixteen research limitations available",
    len(limitations) == 16
)

check(
    "Eight classifier result profiles",
    len(classification) == 8
)

check(
    "Eight selective result profiles",
    len(selective) == 8
)

classification = classification.set_index(
    "configuration"
)

selective = selective.set_index(
    "configuration"
)

print("Final scientific readiness: PASS")
print("Publication artifact integrity: PASS")


# ============================================================
# 8. RESEARCH EXTENSION README
# ============================================================

readme_path = EXT / "README.md"

if readme_path.exists():

    readme_path = EXT / "README_PHASE11.md"

    print(
        "Existing README preserved."
    )

readme = """
# DSHC Research Extension

## Defect-Informed Selective Hierarchical Classification

**Research status:** Scientific evaluation completed.

**Analysis role:** Exploratory extension of the original
Phase 10 independent evaluation.

## Problem Statement

Hierarchical multi-label requirements classification can produce
incorrect, incomplete or empty prediction sets. These failures
limit automation and increase the need for manual review.

DSHC investigates whether requirement-quality defects provide
additional information for identifying classification errors
and managing hierarchical selective decisions.

The extended research investigates the original failure modes,
classification thresholds, contextual representations and the
incremental value of defect information.

## Evaluation Population

| Property | Value |
|---|---:|
| Held-out requirements | 1,726 |
| Leakage components | 75 |
| Outer folds | 3 |
| Development slots | 2,573 |
| Parent categories | 9 |
| Child categories | 40 |
| Classifier configurations | 8 |
| Cluster bootstrap replicates | 10,000 |

The original leakage-controlled evaluation population
and partition structure are preserved.

## Methodology

- Classification failure decomposition.
- Rare-label and training-support analysis.
- Defect information redundancy analysis.
- Gold defect oracle evaluation.
- Alternative defect-variable evaluation.
- Development-only threshold optimization.
- TF-IDF logistic classification.
- Frozen DistilBERT contextual representations.
- Development out-of-fold feature reconstruction.
- Defect-free and defect-informed error estimation.
- Hierarchical action-risk estimation.
- Fixed-coverage selective classification.
- Paired leakage-component bootstrap inference.

The frozen contextual encoder was not fine-tuned.
New supervised estimators and classification thresholds
used development data only.

## Classification Results

| Configuration | Micro-F1 | Macro-F1 | Exact-set accuracy | Empty predictions | Automation eligibility |
|---|---:|---:|---:|---:|---:|
""".lstrip()

for configuration, row in classification.iterrows():

    readme += (
        f"| {configuration} "
        f"| {row['micro_f1']:.4f} "
        f"| {row['macro_f1']:.4f} "
        f"| {row['exact_set_accuracy']:.4f} "
        f"| {row['empty_prediction_rate']:.2%} "
        f"| {row['pooled_maximum_coverage']:.2%} |\n"
    )

readme += """

## Principal Research Findings

1. Empty predictions accounted for 1,265 of the original
   1,393 exact-set errors.

2. Most missed gold labels had training support.

3. Development-selected thresholds substantially improved
   classification performance and automation eligibility.

4. The tuned contextual classifier achieved additional
   observed micro-F1 improvement over tuned TF-IDF.

5. Five of eight configurations supported 80% automation
   coverage in all three outer folds.

6. Predicted non-conformance did not demonstrate consistent
   incremental error-detection improvement.

7. Gold defect oracle and alternative defect variables
   did not establish additional predictive benefit.

8. No feasible classifier achieved the original practical
   defect-informed risk-reduction target at 80% coverage.

9. Rare and training-absent labels remain unresolved
   classification limitations.

## Selective Hierarchical Classification

At matched 80% coverage, the conventional S04 policy
produced the following observed hierarchical risks.

| Configuration | Hierarchical risk |
|---|---:|
"""

for configuration in ["R-B02", "X06_UT"]:

    risk = selective.loc[
        configuration,
        "S04_risk"
    ]

    readme += (
        f"| {configuration} | {risk:.6f} |\n"
    )

readme += """

The tuned contextual classifier achieved a 0.074891
absolute hierarchical risk reduction and a 14.08%
relative reduction.

The exploratory paired 95% confidence interval for
the absolute reduction was [0.040724, 0.108419].

Automation eligibility does not establish correct
classification, acceptable deployment risk or
a formal operational guarantee.

## Original Primary Hypotheses

| Hypothesis | Original scientific decision |
|---|---|
| H1 | Not estimable due to quasi-complete separation |
| H2 | Registered success criteria not met |
| H3 | Not estimable due to primary coverage infeasibility |

The original Phase 10 decisions remain unchanged.

Phase 11 reuses the original held-out population and
must be interpreted as exploratory research.

## Experiment Structure

| Stage | Description |
|---|---|
| 01 | Classification failure analysis |
| 02 | Defect redundancy analysis |
| 03 | Gold defect oracle |
| 04 | Alternative defect variables |
| 05A-05C | Threshold optimization and traditional classifiers |
| 06A-06E | Frozen contextual classification |
| 06CA | Historical artifact reconciliation |
| 07A-07E | Comparative defect-informed error estimation |
| 08A-08F | Hierarchical selective evaluation |
| 09 | Integrated extended scientific findings |
| 10 | Extended publication figures and tables |
| 11 | Final extended scientific closure |

## Folder Structure

- `scripts/`: Experiment implementations.
- `models/`: Development-trained model artifacts.
- `outputs/features/`: Registered operational features.
- `outputs/predictions/`: Locked prediction records.
- `outputs/tables/`: Scientific and publication result tables.
- `outputs/figures/`: Experiment and publication figures.
- `outputs/reports/`: Scientific reports.
- `outputs/validated/`: Integrity records and manifests.

## Publication Artifacts

- Eight publication figures in 600 DPI PNG format.
- Eight corresponding PDF figures.
- Six publication result tables.
- Fourteen integrated scientific findings.
- Sixteen documented research limitations.

Final publication figures are stored in:

`outputs/figures/publication/`

## Reproducibility

Run the scripts from the research repository root
using the registered Python environment.

    cd ~/ACRS_CONFERENCE_RESEARCH
    source ~/Unofficial\\ Thesis/.venv-transformers/bin/activate

Existing locked outputs must not be overwritten.
Use an isolated replication directory for new runs.

The final scientific closure manifest records
verified artifact paths and SHA-256 checksums.

The historical 05B manifest regeneration was
reconciled through Stage 06CA. Original prediction
and embedding locks were preserved. Original
serialized model byte identity was not established
for the regenerated artifacts.

## Research Limitations

The main limitations include the use of one dataset,
exploratory reuse of an evaluated held-out population,
class imbalance, rare-label omissions, limited defect
constructs, conditional bootstrap inference and the
absence of formal operational risk guarantees.

Complete limitations are available in:

`outputs/tables/09_research_limitations.csv`

## Conclusion

Development-selected thresholds and contextual
representations provided substantial observed
classification and automation-eligibility improvements.

The evaluated defect-informed extensions did not
establish consistent incremental predictive or
selective-risk improvement.

Positive and negative results are preserved without
replacing the original primary specifications.

Independent external evaluation is required before
making confirmatory claims about the extensions.
"""


# ============================================================
# 9. OUTPUT PREFLIGHT
# ============================================================

R.mkdir(
    parents=True,
    exist_ok=True
)

stage_path = (
    T / "11_extension_stage_register.csv"
)

reconciliation_path = (
    T / "11_historical_reference_register.csv"
)

inventory_path = (
    V / "11_verified_artifact_inventory.csv"
)

validation_path = (
    V / "11_scientific_closure_validation_checks.csv"
)

report_path = (
    R / "11_extended_scientific_closure_report.txt"
)

planned_outputs = [
    readme_path,
    stage_path,
    reconciliation_path,
    inventory_path,
    validation_path,
    report_path,
    CLOSURE
]

for path in planned_outputs:

    check(
        f"Output overwrite prohibited: {relative(path)}",
        not path.exists()
    )

script = Path(__file__).resolve()

VERIFIED[relative(script)] = sha256(script)


# ============================================================
# 10. EXPORT CLOSURE ARTIFACTS
# ============================================================

save_text(
    readme_path,
    readme
)

save_csv(
    stage_path,
    pd.DataFrame(STAGES)
)

save_csv(
    reconciliation_path,
    pd.DataFrame(RECONCILED)
)

save_csv(
    inventory_path,
    pd.DataFrame([
        {
            "path": path,
            "sha256": digest
        }

        for path, digest in sorted(
            VERIFIED.items()
        )
    ])
)

report = f"""
========================================================================
DSHC RESEARCH
PHASE 11 | FINAL EXTENDED SCIENTIFIC CLOSURE
========================================================================

Scientific closure: APPROVED
Research role: EXPLORATORY

Verified extension stage records: {len(STAGES)}
Unique registered artifact paths: {len(VERIFIED)}
Historical references reconciled: {len(RECONCILED)}

Held-out requirements: 1726
Leakage components: 75
Classifier configurations: 8
Scientific findings: 14
Research limitations: 16

Publication figures: 8
Publication tables: 6
Publication artifacts: 22

Original Phase 10 scientific decisions: PRESERVED
Positive findings: PRESERVED
Negative findings: PRESERVED

Confirmatory extension claims: NOT AUTHORIZED
External confirmatory validation: NOT PERFORMED
New primary classifier selection: NOT PERFORMED
Additional training during closure: NO

Historical 05B reconciliation: PRESERVED
Original regenerated model byte identity: NOT ESTABLISHED

Publication artifact integrity: PASS
Visual publication review: RESEARCHER RESPONSIBILITY

Frozen artifacts modified by closure: NO

README: {relative(readme_path)}

Validation checks: {len(CHECKS)}
Failed validation checks: 0

NEXT PHASE: RESEARCH PAPER PREPARATION

========================================================================
""".strip() + "\n"

save_text(
    report_path,
    report
)

save_csv(
    validation_path,
    pd.DataFrame(CHECKS)
)

manifest = {
    "research_name": "DSHC",
    "phase": 11,
    "script": "11_extended_scientific_closure.py",
    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),
    "status": "EXTENDED_SCIENTIFIC_CLOSURE_APPROVED",
    "researcher_explicit_approval": True,
    "analysis_role": "EXPLORATORY",

    "heldout_requirements": 1726,
    "leakage_components": 75,
    "classifier_configurations": 8,

    "extension_stage_records_verified": len(STAGES),
    "unique_artifact_paths_verified": len(VERIFIED),
    "historical_references_reconciled": len(RECONCILED),

    "integrated_scientific_findings": 14,
    "research_limitations": 16,

    "publication_figures": 8,
    "publication_tables": 6,
    "publication_artifacts": 22,

    "original_phase10_preserved": True,
    "original_primary_decisions_changed": False,
    "confirmatory_claims_authorized": False,
    "external_confirmatory_validation_performed": False,
    "new_primary_classifier_selected": False,
    "additional_model_training_performed": False,
    "frozen_artifacts_modified": False,

    "original_regenerated_model_byte_identity_established": False,
    "visual_publication_review": "RESEARCHER_RESPONSIBILITY",

    "validation_checks": len(CHECKS),
    "failed_validation_checks": 0,

    "readme_path": relative(readme_path),

    "original_closure_sha256": ORIGINAL_HASH,
    "integrated_findings_sha256": EXPECTED["09"],
    "publication_manifest_sha256": EXPECTED["10"],
    "reconciliation_manifest_sha256": EXPECTED["06CA"],

    "verified_stage_manifests": STAGES,
    "historical_reconciliations": RECONCILED,

    "source_artifacts": VERIFIED,

    "exported_artifacts": [
        {
            "path": relative(path),
            "sha256": sha256(path)
        }
        for path in SAVED
    ]
}

save_json(
    CLOSURE,
    manifest
)


# ============================================================
# 11. FINAL SCIENTIFIC SUMMARY
# ============================================================

print("\n" + "=" * 72)
print("11 | FINAL EXTENDED SCIENTIFIC CLOSURE SUMMARY")
print("=" * 72)

print("Extension stage records verified :", len(STAGES))
print("Unique artifact paths verified   :", len(VERIFIED))
print("Historical references reconciled :", len(RECONCILED))
print("Held-out requirements            : 1726")
print("Leakage components               : 75")
print("Classifier configurations        : 8")
print("Scientific findings              : 14")
print("Research limitations             : 16")
print("Publication figures              : 8")
print("Publication tables               : 6")
print("Publication artifacts            : 22")
print("Validation checks                :", len(CHECKS))
print("Failed validation checks         : 0")

print("\nRESEARCH STATUS")
print("Original Phase 10 conclusions    : PRESERVED")
print("Extended empirical evaluation    : COMPLETED")
print("Scientific findings              : CONSOLIDATED")
print("Negative findings                : PRESERVED")
print("Historical provenance            : VERIFIED")
print("Publication artifact integrity   : PASS")
print("Final README                     : GENERATED")
print("Additional model training        : NO")
print("Confirmatory extension claims    : PROHIBITED")
print("Scientific closure               : APPROVED")
print("Frozen artifacts modified        : NO")

print("\nREADME LOCATION")
print(relative(readme_path))

print("\nFINAL SCIENTIFIC CLOSURE CHECKSUM")
print(sha256(CLOSURE))

print("\nNEXT PHASE: RESEARCH PAPER PREPARATION")

print("\n" + "=" * 72)
print("11 | EXTENDED SCIENTIFIC CLOSURE COMPLETED")
print("=" * 72)