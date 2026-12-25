from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd


WORK = Path("experiments/independent_evaluation")
TABLES = WORK / "outputs/tables"
VALIDATED = WORK / "outputs/validated"
REPORTS = WORK / "outputs/reports"
CONFIGS = WORK / "configs"

AUTH_HASH = (
    "ac0ff624f20b6b02359856d08fcd532311"
    "0cd34435e8181035c0299f26e5d701"
)

PREDICTION_HASH = (
    "44fb3cccfa406f029fdd96ee48fff15087"
    "eabaf30bce22934f8887d0f7779c73"
)

OUTCOME_HASH = (
    "8d3c22852df6bc20e9a4c7aa4f54bd84c"
    "3a67024c0df1364170f166d4a557f61"
)

CHECKS = []
SOURCES = {}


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


def register(path):

    path = Path(path)
    SOURCES[str(path)] = sha256(path)


def read_json(path, expected=None):

    if expected is not None:

        check(
            f"Checksum: {path.name}",
            sha256(path) == expected
        )

    register(path)

    return json.loads(path.read_text())


def verify_manifest(manifest, count):

    artifacts = manifest["exported_artifacts"]

    check("Expected locked artifact count", len(artifacts) == count)

    for item in artifacts:

        path = Path(item["path"])

        check(
            f"Locked artifact: {path.name}",
            sha256(path) == item["sha256"]
        )

        register(path)


def read_table(filename, expected_rows):

    path = TABLES / filename
    frame = pd.read_csv(path)

    check(
        f"Expected table records: {filename}",
        len(frame) == expected_rows
    )

    register(path)

    return frame


def bool_values(series):

    values = (
        series.astype(str)
        .str.strip()
        .str.lower()
    )

    check(
        "Valid Boolean encoding",
        values.isin([
            "true", "false", "1", "0", "1.0", "0.0"
        ]).all()
    )

    return values.isin(["true", "1", "1.0"])


def one(frame, condition):

    result = frame.loc[condition]

    check("Unique result profile", len(result) == 1)

    return result.iloc[0]


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 10 | INDEPENDENT EMPIRICAL EVALUATION")
print("04 | INTEGRATED SCIENTIFIC FINDINGS")
print("=" * 72)

REPORTS.mkdir(parents=True, exist_ok=True)

# 1. Verify registered empirical execution.

auth = read_json(
    CONFIGS / "11_test_execution_authorization.json",
    AUTH_HASH
)

readiness = read_json(
    CONFIGS / "phase10_03_outer_test_readiness_contract.json",
    auth["outer_test_readiness_contract_sha256"]
)

for name, digest in readiness["source_artifacts"].items():

    check(
        f"Registered source: {name}",
        sha256(name) == digest
    )

    register(name)

predictions = read_json(
    VALIDATED / "phase10_outer_test_prediction_manifest.json",
    PREDICTION_HASH
)

outcomes = read_json(
    VALIDATED / "phase10_outer_test_outcome_manifest.json",
    OUTCOME_HASH
)

verify_manifest(predictions, 18)
verify_manifest(outcomes, 9)

check(
    "Prediction authorization verified",
    predictions["authorization_sha256"] == AUTH_HASH
)

check(
    "Outcome authorization verified",
    outcomes["authorization_sha256"] == AUTH_HASH
)

check(
    "Outcome manifest linked to locked predictions",
    outcomes["prediction_manifest_sha256"] == PREDICTION_HASH
)

check(
    "Prediction lock preceded outcome access",
    predictions["outer_test_outcomes_loaded"] is False
)

# 2. Verify empirical validation reports.

validation_files = {
    VALIDATED / "phase10_02B_empirical_validation_checks.csv": 67,
    VALIDATED / "phase10_02C_empirical_validation_checks.csv": 863,
    VALIDATED / "phase10_02D_empirical_validation_checks.csv": 76,
    TABLES / "phase10_02E_empirical_validation_checks.csv": 75
}

for path, count in validation_files.items():

    frame = pd.read_csv(path)

    check(
        f"Validation records: {path.name}",
        len(frame) == count
    )

    check(
        f"All checks passed: {path.name}",
        bool_values(frame["passed"]).all()
    )

    register(path)

# 3. Recover empirical result tables.

primary = read_table(
    "phase10_02B_empirical_primary_inference.csv", 3
)

classification = read_table(
    "phase10_02C_empirical_classification_metrics.csv", 8
)

probability = read_table(
    "phase10_02C_empirical_probability_metrics.csv", 24
)

selective = read_table(
    "phase10_02C_empirical_pooled_selective_metrics.csv", 77
)

aurc = read_table(
    "phase10_02C_empirical_common_range_aurc.csv", 5
)

costs = read_table(
    "phase10_02C_empirical_loss_sensitivity.csv", 693
)

subsets = read_table(
    "phase10_02D_empirical_subset_results.csv", 11
)

influence = read_table(
    "phase10_02D_empirical_component_influence.csv", 75
)

weighted = read_table(
    "phase10_02D_empirical_equal_component_inference.csv", 3
)

sensitivity = read_table(
    "phase10_02D_empirical_sensitivity_register.csv", 12
)

association = read_table(
    "phase10_02E_empirical_association_results.csv", 20
)

constraints = read_table(
    "phase10_02B_empirical_H3_constraints.csv", 2
)

p = primary.set_index("hypothesis")

pooled_classification = classification.loc[
    classification["fold"].astype(str).eq("POOLED")
].set_index("level")

pooled_probability = probability.loc[
    probability["fold"].astype(str).eq("POOLED")
].set_index("model")

child = pooled_classification.loc["child"]
e03 = pooled_probability.loc["E03"]
e04 = pooled_probability.loc["E04"]

check(
    "Primary AP difference reproduced",
    np.isclose(
        e04["average_precision"] - e03["average_precision"],
        p.loc["H2", "point_estimate"],
        atol=1e-10,
        rtol=0
    )
)

check(
    "Child error prevalence reproduced",
    np.isclose(
        1 - child["exact_set_accuracy"],
        e03["prevalence"]
    )
)

# 4. Recover exact eligibility ceilings.

coverage_rows = []
supervision_frames = []

expected_folds = {1: 562, 2: 507, 3: 657}

for fold, records in expected_folds.items():

    prediction_path = (
        WORK / "outputs/predictions/locked"
        / f"test_outer_{fold:02d}_predictions.csv"
    )

    frame = pd.read_csv(
        prediction_path,
        usecols=[
            "requirementID",
            "fine_eligible",
            "parent_eligible",
            "automated_eligible"
        ],
        dtype={"requirementID": str}
    )

    register(prediction_path)

    fine = bool_values(frame["fine_eligible"])
    parent = bool_values(frame["parent_eligible"])
    automated = bool_values(frame["automated_eligible"])

    check(
        f"Fold {fold}: prediction alignment",
        len(frame) == records
        and frame["requirementID"].is_unique
    )

    check(
        f"Fold {fold}: action eligibility",
        np.array_equal(automated, fine | parent)
    )

    coverage_rows.append({
        "outer_fold": fold,
        "records": records,
        "fine_eligible": int(fine.sum()),
        "parent_eligible": int(parent.sum()),
        "automated_eligible": int(automated.sum()),
        "fine_coverage_ceiling": float(fine.mean()),
        "automated_coverage_ceiling": float(automated.mean()),
        "coverage_80_feasible": (
            int(automated.sum()) >= int(np.ceil(0.8 * records))
        )
    })

    supervision_path = (
        VALIDATED / "outer_test"
        / f"test_outer_{fold:02d}_evaluation_supervision.csv"
    )

    supervision = pd.read_csv(
        supervision_path,
        usecols=[
            "requirementID",
            "leakage_group",
            "child_exact_set_error",
            "any_training_absent_gold_label"
        ],
        dtype={
            "requirementID": str,
            "leakage_group": str
        }
    )

    register(supervision_path)

    check(
        f"Fold {fold}: supervision alignment",
        len(supervision) == records
        and set(supervision["requirementID"])
        == set(frame["requirementID"])
    )

    supervision_frames.append(supervision)

coverage = pd.DataFrame(coverage_rows)

supervision = pd.concat(
    supervision_frames,
    ignore_index=True
)

check(
    "Complete held-out population",
    len(supervision) == 1726
    and supervision["requirementID"].is_unique
)

check(
    "Complete leakage component population",
    supervision["leakage_group"].nunique() == 75
)

pooled_ceiling = (
    coverage["automated_eligible"].sum() / 1726
)

common_ceiling = coverage[
    "automated_coverage_ceiling"
].min()

check(
    "Primary coverage feasibility reproduced",
    bool(coverage["coverage_80_feasible"].all())
    == bool_values(
        pd.Series([p.loc["H3", "coverage_feasible_all_folds"]])
    ).iloc[0]
)

# 5. Diagnose separation-related support.

support = (
    supervision.groupby("any_training_absent_gold_label")
    ["child_exact_set_error"]
    .agg(["size", "sum", "mean"])
    .reset_index()
    .rename(columns={
        "size": "records",
        "sum": "error_records",
        "mean": "error_rate"
    })
)

check(
    "Error outcome totals reproduced",
    support["error_records"].sum()
    == e03["positive_records"]
)

# 6. Matched descriptive selective comparisons.

paired_rows = []

for target in [0.1, 0.2, 0.3]:

    selected = selective.loc[
        selective["mode"].eq("DESCRIPTIVE_FIXED_COVERAGE")
        & np.isclose(selective["target"], target)
        & selective["policy"].isin(["S04", "S05"])
    ].set_index("policy")

    check(
        f"Matched descriptive coverage: {target}",
        len(selected) == 2
        and bool_values(selected["all_folds_valid"]).all()
        and selected["retained_records"].nunique() == 1
    )

    s04 = selected.loc["S04"]
    s05 = selected.loc["S05"]

    paired_rows.append({
        "coverage_target": target,
        "actual_coverage": s04["actual_coverage"],
        "retained_records": int(s04["retained_records"]),
        "S04_risk": s04["selective_risk"],
        "S05_risk": s05["selective_risk"],
        "risk_reduction_S04_minus_S05": (
            s04["selective_risk"] - s05["selective_risk"]
        ),
        "specificity_loss": (
            s04["specificity"] - s05["specificity"]
        ),
        "correct_child_recall_loss": (
            s04["correct_child_recall"]
            - s05["correct_child_recall"]
        ),
        "analysis_role": "DESCRIPTIVE_ONLY"
    })

paired = pd.DataFrame(paired_rows)

transfer = selective.loc[
    selective["mode"].eq("CALIBRATION_THRESHOLD_TRANSFER")
].copy()

transfer["target_gap"] = (
    transfer["selective_risk"] - transfer["target"]
)

# 7. Integrated scientific findings.

a01 = one(
    association,
    association["scope"].eq("POOLED")
    & association["model"].eq("A01")
)

a04 = association.loc[
    association["scope"].eq("POOLED")
    & association["model"].eq("A04")
]

a05 = one(
    subsets,
    subsets["analysis"].eq("SA08_TRAINING_SUPPORTED_LABELS")
)

h2_weighted = one(
    weighted,
    weighted["hypothesis"].eq("H2")
)

findings = [
    {
        "id": "F01",
        "finding": "Primary classification limitation",
        "evidence": (
            f"Child micro-F1={child['micro_f1']:.6f}; "
            f"empty child rate={child['empty_prediction_rate']:.6f}; "
            f"exact-set error={e03['prevalence']:.6f}"
        ),
        "role": "HELD_OUT_DESCRIPTIVE"
    },
    {
        "id": "F02",
        "finding": "Primary adjusted association not estimable",
        "evidence": str(p.loc["H1", "model_status"]),
        "role": "PRIMARY_H1"
    },
    {
        "id": "F03",
        "finding": "Positive exploratory association",
        "evidence": (
            f"A01 RD={a01['risk_difference']:.6f}; "
            f"A04 RD range="
            f"{a04['risk_difference'].min():.6f} to "
            f"{a04['risk_difference'].max():.6f}; "
            f"A05 RD={a05['H1_risk_difference']:.6f}"
        ),
        "role": "EXPLORATORY_POINT_ESTIMATES"
    },
    {
        "id": "F04",
        "finding": "Incremental defect benefit not supported",
        "evidence": (
            f"H2 AP gain={p.loc['H2', 'point_estimate']:.6f}; "
            f"adjusted CI="
            f"[{p.loc['H2', 'adjusted_ci_lower']:.6f}, "
            f"{p.loc['H2', 'adjusted_ci_upper']:.6f}]"
        ),
        "role": "PRIMARY_H2"
    },
    {
        "id": "F05",
        "finding": "Equal-component sensitivity",
        "evidence": (
            f"Weighted AP gain="
            f"{h2_weighted['point_estimate']:.6f}; "
            f"negative subset profiles="
            f"{int((subsets['H2_AP_gain'] < 0).sum())}/"
            f"{len(subsets)}"
        ),
        "role": "SECONDARY_SENSITIVITY"
    },
    {
        "id": "F06",
        "finding": "Primary selective coverage limitation",
        "evidence": (
            f"Pooled ceiling={pooled_ceiling:.6f}; "
            f"common ceiling={common_ceiling:.6f}; "
            f"80% feasible folds="
            f"{coverage['coverage_80_feasible'].sum()}/3"
        ),
        "role": "PRIMARY_H3_FEASIBILITY"
    },
    {
        "id": "F07",
        "finding": "Lower-coverage policy sensitivity",
        "evidence": (
            f"Feasible descriptive comparisons={len(paired)}; "
            f"positive S05 risk reductions="
            f"{int((paired['risk_reduction_S04_minus_S05'] > 0).sum())}"
        ),
        "role": "DESCRIPTIVE_ONLY"
    },
    {
        "id": "F08",
        "finding": "Empirical threshold transfer",
        "evidence": (
            "Policies exceeding transferred risk targets="
            f"{int((transfer['target_gap'] > 0).sum())}/"
            f"{len(transfer)}"
        ),
        "role": "SECONDARY_CALIBRATION"
    }
]

limitations = [
    "Single-corpus evaluation; no external generalization claim.",
    "Primary conditional population of product-quality requirements.",
    "Historical annotation reliability is not transferable.",
    "Released annotation correctness is not independently established.",
    "Structural separation prevents primary H1 estimation.",
    "Exploratory penalized associations lack confirmatory intervals.",
    "Primary B02 classification has limited child recall.",
    "Primary 80% selective coverage is infeasible.",
    "No registered common-range AURC estimate is available.",
    "Prediction-only bootstrap excludes complete retraining variability.",
    "Empirical calibration provides no formal risk guarantee.",
    "SA05, SA09, SA11 and SA12 were explicitly deferred.",
    "Protocol follows prior corpus exploration; not independent preregistration.",
    "Practical effect criteria are planning assumptions, not practitioner-validated."
]

# 8. Save integrated artifacts.

outputs = {
    "coverage_ceiling": coverage,
    "training_label_support": support,
    "matched_descriptive_policies": paired,
    "threshold_transfer": transfer,
    "scientific_findings": pd.DataFrame(findings),
    "research_limitations": pd.DataFrame({
        "limitation": limitations
    })
}

artifacts = []

for name, frame in outputs.items():

    path = TABLES / f"phase10_04_{name}.csv"

    frame.to_csv(path, index=False)
    artifacts.append(path)

report_path = REPORTS / "phase10_04_integrated_findings.md"

lines = [
    "# DSHC Research: Integrated Empirical Findings",
    "",
    "Population: 1,726 held-out requirements; 75 leakage components.",
    "",
    "## Primary hypotheses",
    ""
]

for hypothesis, row in p.iterrows():

    lines.append(
        f"- **{hypothesis}:** {row['model_status']}; "
        f"{row['primary_decision']}."
    )

lines.extend(["", "## Scientific findings", ""])

for item in findings:

    lines.append(
        f"- **{item['finding']}:** {item['evidence']}."
    )

lines.extend(["", "## Research limitations", ""])
lines.extend(f"- {item}" for item in limitations)

lines.extend([
    "",
    "## Conclusion",
    "",
    "The evaluated defect-informed configuration did not "
    "demonstrate practically meaningful incremental error "
    "prediction improvement. Exploratory associations suggest "
    "a relationship between defects and error, but the primary "
    "adjusted association is not estimable. Primary selective "
    "coverage remains infeasible. Lower-coverage results "
    "are descriptive and do not replace H3."
])

report_path.write_text(
    "\n".join(lines) + "\n"
)

artifacts.append(report_path)

check(
    "Integrated scientific finding count",
    len(findings) == 8
)

validation_path = (
    VALIDATED / "phase10_04_integrated_validation_checks.csv"
)

pd.DataFrame(CHECKS).to_csv(
    validation_path,
    index=False
)

artifacts.append(validation_path)

register(Path(__file__))

manifest = {
    "research_name": "DSHC",
    "status": "INTEGRATED_EMPIRICAL_FINDINGS",
    "records": 1726,
    "components": 75,
    "primary_hypotheses_preserved": True,
    "additional_predictive_training": False,
    "deferred_extensions": ["SA05", "SA09", "SA11", "SA12"],
    "scientific_findings": len(findings),
    "limitations": len(limitations),
    "source_artifacts": SOURCES,
    "exported_artifacts": [
        {
            "path": str(path),
            "sha256": sha256(path)
        }
        for path in artifacts
    ]
}

manifest_path = (
    VALIDATED / "phase10_04_integrated_findings_manifest.json"
)

manifest_path.write_text(
    json.dumps(manifest, indent=2)
)

print("\n" + "=" * 72)
print("04 | FINAL INTEGRATED FINDINGS SUMMARY")
print("=" * 72)

print("Held-out requirements        : 1726")
print("Leakage components           : 75")
print("Empirical validation checks  : 1081")
print("Integrated result tables     : 12")
print(f"Scientific findings          : {len(findings)}")
print(f"Research limitations         : {len(limitations)}")
print(f"Validation checks            : {len(CHECKS)}")
print("Failed validation checks     : 0")

print("\nCOVERAGE CEILINGS")
print(coverage.to_string(index=False))

print("\nTRAINING LABEL SUPPORT")
print(support.to_string(index=False))

print("\nMATCHED DESCRIPTIVE RESULTS")
print(paired.to_string(index=False))

print("\nCOMPONENT INFLUENCE")
print(
    influence["H2_AP_gain"].describe().to_string()
)

print("\nPRIMARY SCIENTIFIC DECISIONS")
print(
    primary[
        ["hypothesis", "model_status", "primary_decision"]
    ].to_string(index=False)
)

print("\nRESEARCH STATUS")
print("Empirical evaluation          : COMPLETED")
print("Scientific findings           : CONSOLIDATED")
print("Negative findings             : PRESERVED")
print("Deferred extensions           : DOCUMENTED")
print("Additional model training     : NO")
print("Publication figures           : PENDING")
print("Phase 10 scientific closure   : PENDING")
print("Frozen artifacts modified     : NO")

print("\nIntegrated manifest checksum:")
print(sha256(manifest_path))

print("\n" + "=" * 72)
print("04 | INTEGRATED SCIENTIFIC FINDINGS COMPLETED")
print("=" * 72)
