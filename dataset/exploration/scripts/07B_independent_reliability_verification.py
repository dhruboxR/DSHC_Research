from pathlib import Path
from datetime import datetime
from io import BytesIO
import hashlib
import json
import zipfile
import re

import pandas as pd
import numpy as np

from sklearn.metrics import cohen_kappa_score

# ============================================================
# 07B | INDEPENDENT ANNOTATION RELIABILITY VERIFICATION
# ============================================================

ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"
OUTPUT = ROOT / "dataset/exploration/outputs"

DATASET = OUTPUT / "validated/Promise++_utf8_candidate.csv"
MANIFEST = OUTPUT / "validated/01C_dataset_provenance_manifest.json"

ARCHIVE = ROOT / "replication/Archive.zip"
REPLICATION = ROOT / "replication/replication_package.zip"

REPORT_DIR = OUTPUT / "reports"
TABLE_DIR = OUTPUT / "tables"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)

REPORT = []
RELIABILITY = []
RECONCILIATION = []
DISAGREEMENTS = []
REPORTED_COMPARISONS = []
SAVED = []


def log(message=""):
    print(message)
    REPORT.append(str(message))


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def save_table(name, records):

    path = TABLE_DIR / name

    if not isinstance(records, pd.DataFrame):
        records = pd.DataFrame(records)

    records.to_csv(path, index=False, encoding="utf-8")
    SAVED.append(path)


def read_member(archive_path, member_path):

    with zipfile.ZipFile(archive_path) as archive:

        matches = [
            member
            for member in archive.infolist()
            if member.filename == member_path
        ]

        if not matches:
            raise FileNotFoundError(member_path)

        copies = [
            archive.read(member)
            for member in matches
        ]

        if len({sha256(data) for data in copies}) != 1:
            raise ValueError(
                f"Conflicting archive members: {member_path}"
            )

        return copies[0]


def read_csv_member(archive_path, member_path):

    return pd.read_csv(
        BytesIO(read_member(archive_path, member_path)),
        encoding="utf-8-sig",
        dtype=str,
        keep_default_na=False,
        na_filter=False
    )


def canonical_labels(value):

    return "; ".join(sorted({
        token.strip()
        for token in value.split(";")
        if token.strip()
    }))


def normalize_text(value):

    return re.sub(r"\s+", " ", value).strip()


def verify_ids(table, name):

    ids = table["RequirementID"].str.strip()

    if ids.eq("").any() or ids.duplicated().any():
        raise ValueError(f"Invalid IDs in {name}")

    table["RequirementID"] = ids


def agreement_statistics(a, b):

    a = pd.Series(a).astype(str).reset_index(drop=True)
    b = pd.Series(b).astype(str).reset_index(drop=True)

    if len(a) != len(b):
        raise ValueError("Unaligned annotation pairs")

    n = len(a)

    if n == 0:

        return {
            "n": 0,
            "agreements": 0,
            "disagreements": 0,
            "agreement": np.nan,
            "cohen_kappa": np.nan,
            "mean_jaccard": np.nan
        }

    agreements = int(a.eq(b).sum())

    categories = sorted(set(a) | set(b))

    kappa = (
        cohen_kappa_score(a, b, labels=categories)
        if len(categories) > 1
        else np.nan
    )

    jaccard_scores = []

    for x, y in zip(a, b):

        set_a = set(x.split("; ")) - {""}
        set_b = set(y.split("; ")) - {""}

        union = set_a | set_b

        score = (
            len(set_a & set_b) / len(union)
            if union else 1.0
        )

        jaccard_scores.append(score)

    return {
        "n": n,
        "agreements": agreements,
        "disagreements": n - agreements,
        "agreement": agreements / n,
        "cohen_kappa": kappa,
        "mean_jaccard": float(np.mean(jaccard_scores))
    }


def binary_statistics(a, b):

    a = pd.Series(a).astype(str).reset_index(drop=True)
    b = pd.Series(b).astype(str).reset_index(drop=True)

    if not a.isin(["0", "1"]).all():
        raise ValueError("Unexpected binary label in assessor A")

    if not b.isin(["0", "1"]).all():
        raise ValueError("Unexpected binary label in assessor B")

    result = agreement_statistics(a, b)

    for x in ["0", "1"]:
        for y in ["0", "1"]:

            result[f"n{x}{y}"] = int(
                (a.eq(x) & b.eq(y)).sum()
            )

    result["pabak"] = 2 * result["agreement"] - 1

    result["assessor_a_positive_pct"] = (
        100 * a.eq("1").mean()
    )

    result["assessor_b_positive_pct"] = (
        100 * b.eq("1").mean()
    )

    return result


log("=" * 80)
log("07B | INDEPENDENT ANNOTATION RELIABILITY VERIFICATION")
log("=" * 80)

log(f"Execution time: {datetime.now().isoformat()}")

# ============================================================
# 1. DATASET PROVENANCE
# ============================================================

manifest = json.loads(
    MANIFEST.read_text(encoding="utf-8")
)

actual_hash = sha256(DATASET.read_bytes())

if actual_hash != manifest["candidate_sha256"]:
    raise ValueError("Dataset checksum verification failed")

df = pd.read_csv(
    DATASET,
    dtype=str,
    encoding="utf-8",
    keep_default_na=False,
    na_filter=False
)

assert len(df) == 3650
assert df["requirementID"].is_unique

log("\n1. DATASET PROVENANCE")
log("-" * 80)
log(f"Released records: {len(df)}")
log("Provenance checksum: PASS")

released = df.set_index("requirementID")

# ============================================================
# 2. LOAD ORIGINAL RATER ANNOTATIONS
# ============================================================

log("\n2. ORIGINAL RATER ANNOTATION RECONCILIATION")
log("-" * 80)

original = read_csv_member(
    ARCHIVE,
    "outputs/intra_rater_reliability/inputs/"
    "original_rater_annotations.csv"
)

verify_ids(original, "original_rater_annotations")

original = original.set_index("RequirementID")

common_ids = released.index.intersection(original.index)

only_original = original.index.difference(released.index)
only_released = released.index.difference(original.index)

log(f"Original annotation records: {len(original)}")
log(f"Released records          : {len(released)}")
log(f"Common IDs                : {len(common_ids)}")
log(f"Original-only IDs         : {list(only_original)}")
log(f"Released-only IDs         : {list(only_released)}")

for requirement_id in only_original:

    RECONCILIATION.append({
        "requirementID": requirement_id,
        "issue": "ORIGINAL_ONLY_ID",
        "original_value": original.at[
            requirement_id, "RequirementText"
        ],
        "released_value": ""
    })

for requirement_id in only_released:

    RECONCILIATION.append({
        "requirementID": requirement_id,
        "issue": "RELEASED_ONLY_ID",
        "original_value": "",
        "released_value": released.at[
            requirement_id, "requirementText"
        ]
    })

rater = original.loc[common_ids].copy()
ref = released.loc[common_ids].copy()

project_match = rater["ProjectID"].eq(ref["projectID"])

if not project_match.all():
    raise ValueError("Project ID mismatch after ID alignment")

exact_text_match = rater["RequirementText"].eq(
    ref["requirementText"]
)

normalized_text_match = (
    rater["RequirementText"].apply(normalize_text)
    .eq(ref["requirementText"].apply(normalize_text))
)

log(f"Project ID matches       : {project_match.sum()}")
log(f"Exact text matches       : {exact_text_match.sum()}")
log(f"Normalized text matches  : {normalized_text_match.sum()}")

for requirement_id in common_ids[~exact_text_match]:

    RECONCILIATION.append({
        "requirementID": requirement_id,
        "issue": (
            "WHITESPACE_ONLY_TEXT_DIFFERENCE"
            if normalized_text_match.at[requirement_id]
            else "TEXT_VERSION_DIFFERENCE"
        ),
        "original_value": rater.at[
            requirement_id, "RequirementText"
        ],
        "released_value": ref.at[
            requirement_id, "requirementText"
        ]
    })

# ============================================================
# 3. ORIGINAL INTER-RATER AGREEMENT
# ============================================================

log("\n3. ORIGINAL INTER-RATER AGREEMENT")
log("-" * 80)

VARIABLES = {
    "requirementType": (
        "Rater1ReqType",
        "Rater2ReqType",
        False
    ),
    "constraintCategory": (
        "Rater1ConstraintCat",
        "Rater2ConstraintCat",
        False
    ),
    "isConforming": (
        "isConforming",
        "Rater2isConforming",
        True
    ),
    "isAtomic": (
        "Rater1isAtomic",
        "Rater2isAtomic",
        True
    ),
    "isAmbiguous": (
        "Rater1isAmbiguous",
        "Rater2isAmbiguous",
        True
    ),
    "hasQualityProperty": (
        "Rater1hasQualityProperties",
        "Rater2hasQualityProperties",
        True
    ),
    "characteristic": (
        "Rater1SQuaRECharacteristic",
        "Rater2SQuaRECharacteristic",
        False
    ),
    "subCharacteristic": (
        "Rater1SQuaRESubcharacteristics",
        "Rater2SQuaRESubcharacteristics",
        False
    )
}

all_mask = pd.Series(True, index=ref.index)

nonpilot = ref["pilotFlag"].eq("0")

quality_assessed = ref[
    ["isConforming", "isAtomic", "isAmbiguous"]
].isin(["0", "1"]).all(axis=1)

product_quality = ref["subCharacteristic"].str.strip().ne("")

SCOPES = {
    "all_matched_records": all_mask,
    "released_nonpilot": nonpilot,
    "quality_assessed": quality_assessed,
    "quality_assessed_nonpilot": (
        quality_assessed & nonpilot
    ),
    "product_quality": product_quality,
    "product_quality_nonpilot": (
        product_quality & nonpilot
    ),
    "exact_text_unchanged": exact_text_match
}

for variable, (column_a, column_b, binary) in VARIABLES.items():

    if column_a not in rater or column_b not in rater:
        raise ValueError(f"Missing rater columns: {variable}")

    a = rater[column_a].str.strip()
    b = rater[column_b].str.strip()

    if not binary:

        a = a.apply(canonical_labels)
        b = b.apply(canonical_labels)

    log(f"\nVariable: {variable}")

    for scope, scope_mask in SCOPES.items():

        if binary:

            valid = (
                a.isin(["0", "1"])
                & b.isin(["0", "1"])
            )

        elif variable == "requirementType":

            valid = a.ne("") & b.ne("")

        else:

            # Conditional agreement when both raters
            # supplied an annotation.
            valid = a.ne("") & b.ne("")

        mask = scope_mask & valid

        stats = (
            binary_statistics(a[mask], b[mask])
            if binary
            else agreement_statistics(a[mask], b[mask])
        )

        record = {
            "analysis": "original_inter_rater",
            "variable": variable,
            "scope": scope,
            "assessor_a": column_a,
            "assessor_b": column_b,
            "scope_records": int(scope_mask.sum()),
            "excluded_records": int(
                scope_mask.sum() - mask.sum()
            ),
            "projects": ref.loc[mask, "projectID"].nunique(),
            **stats
        }

        RELIABILITY.append(record)

        log(
            f"  {scope:30s} | "
            f"N={stats['n']:4d} | "
            f"Agreement={stats['agreement']:.4f} | "
            f"Kappa={stats['cohen_kappa']:.4f}"
        )

    # Record-level disagreements for later investigation.

    disagreement = a.ne(b)

    for requirement_id in ref.index[disagreement]:

        DISAGREEMENTS.append({
            "requirementID": requirement_id,
            "projectID": ref.at[requirement_id, "projectID"],
            "variable": variable,
            "rater1": a.at[requirement_id],
            "rater2": b.at[requirement_id],
            "released_label": ref.at[requirement_id, variable],
            "pilotFlag": ref.at[requirement_id, "pilotFlag"],
            "exact_text_match": bool(
                exact_text_match.at[requirement_id]
            )
        })

# ============================================================
# 4. RELEASED LABEL AGREEMENT WITH ORIGINAL RATERS
# ============================================================

log("\n4. RELEASED LABEL AGREEMENT WITH ORIGINAL RATERS")
log("-" * 80)

for variable, (column_a, column_b, binary) in VARIABLES.items():

    target = ref[variable].str.strip()

    if not binary:
        target = target.apply(canonical_labels)

    for assessor, column in [
        ("Rater1", column_a),
        ("Rater2", column_b)
    ]:

        values = rater[column].str.strip()

        if binary:

            mask = (
                target.isin(["0", "1"])
                & values.isin(["0", "1"])
            )

        else:

            values = values.apply(canonical_labels)
            mask = target.ne("") & values.ne("")

        stats = (
            binary_statistics(values[mask], target[mask])
            if binary
            else agreement_statistics(values[mask], target[mask])
        )

        RELIABILITY.append({
            "analysis": "rater_vs_released",
            "variable": variable,
            "scope": "jointly_annotated",
            "assessor_a": assessor,
            "assessor_b": "released",
            "projects": ref.loc[mask, "projectID"].nunique(),
            **stats
        })

        log(
            f"{variable:22s} | {assessor} | "
            f"N={stats['n']:4d} | "
            f"Kappa={stats['cohen_kappa']:.4f}"
        )

# ============================================================
# 5. RECOMPUTE AMBIGUITY REANNOTATION AGREEMENT
# ============================================================

log("\n5. AMBIGUITY REANNOTATION AGREEMENT")
log("-" * 80)

paired = read_csv_member(
    ARCHIVE,
    "outputs/intra_rater_reliability/inputs/paired_labels.csv"
)

expert = read_csv_member(
    ARCHIVE,
    "outputs/reliability/results/paired_labels.csv"
)

sample = read_csv_member(
    ARCHIVE,
    "outputs/intra_rater_reliability/inputs/sample_key.csv"
)

for name, table in [
    ("paired", paired),
    ("expert", expert),
    ("sample", sample)
]:

    verify_ids(table, name)

    if len(table) != 350:
        raise ValueError(f"Unexpected sample size: {name}")

paired = paired.set_index("RequirementID")
expert = expert.set_index("RequirementID")
sample = sample.set_index("RequirementID")

if not (
    set(paired.index)
    == set(expert.index)
    == set(sample.index)
):
    raise ValueError("Reannotation sample ID mismatch")

expert = expert.loc[paired.index]
sample = sample.loc[paired.index]

audit_ref = released.loc[paired.index]

for table in [paired, expert, sample]:

    if not table["ProjectID"].eq(
        audit_ref["projectID"]
    ).all():

        raise ValueError("Reannotation project mismatch")

log(f"Audit sample records : {len(paired)}")
log(f"Audit sample projects: {paired['ProjectID'].nunique()}")

comparisons = [
    (
        "original_inter_rater_sample",
        paired["original_Rater1"],
        paired["original_Rater2"]
    ),
    (
        "Rater1_original_vs_delayed",
        paired["original_Rater1"],
        paired["delayed_Rater1"]
    ),
    (
        "Rater2_original_vs_delayed",
        paired["original_Rater2"],
        paired["delayed_Rater2"]
    ),
    (
        "delayed_inter_rater",
        paired["delayed_Rater1"],
        paired["delayed_Rater2"]
    ),
    (
        "expert_vs_released_labels",
        expert["expert"],
        expert["released_label"]
    ),
    (
        "expert_vs_current_zenodo",
        expert["expert"],
        audit_ref["isAmbiguous"]
    )
]

audit_results = {}

for name, a, b in comparisons:

    stats = binary_statistics(a, b)

    audit_results[name] = stats

    RELIABILITY.append({
        "analysis": "ambiguity_reannotation",
        "variable": "isAmbiguous",
        "scope": "350_record_audit_sample",
        "comparison": name,
        "projects": paired["ProjectID"].nunique(),
        **stats
    })

    log(f"\n{name}")
    log(f"  N            : {stats['n']}")
    log(f"  Agreement    : {stats['agreement']:.6f}")
    log(f"  Cohen's kappa: {stats['cohen_kappa']:.6f}")
    log(f"  PABAK        : {stats['pabak']:.6f}")

# ============================================================
# 6. VERIFY REPORTED AMBIGUITY METRICS
# ============================================================

log("\n6. REPORTED VS RECOMPUTED AMBIGUITY METRICS")
log("-" * 80)

reported_intra = read_csv_member(
    ARCHIVE,
    "outputs/intra_rater_reliability/results/"
    "intra_rater_summary.csv"
)

reported_delayed = read_csv_member(
    ARCHIVE,
    "outputs/intra_rater_reliability/results/"
    "delayed_inter_rater_secondary.csv"
)

reported_expert = read_csv_member(
    ARCHIVE,
    "outputs/reliability/results/expert_agreement.csv"
)

reported_rows = {
    row["comparison"]: row
    for _, row in reported_intra.iterrows()
}

reported_rows["delayed_inter_rater"] = (
    reported_delayed.iloc[0]
)

reported_rows["expert_vs_released_labels"] = (
    reported_expert.iloc[0]
)

TOLERANCE = 1e-8

for name, row in reported_rows.items():

    if name not in audit_results:
        continue

    computed = audit_results[name]

    for metric in ["agreement", "cohen_kappa", "pabak"]:

        reported = float(row[metric])
        calculated = computed[metric]

        difference = calculated - reported

        status = (
            "MATCH"
            if abs(difference) <= TOLERANCE
            else "REVIEW"
        )

        REPORTED_COMPARISONS.append({
            "comparison": name,
            "metric": metric,
            "reported": reported,
            "recomputed": calculated,
            "difference": difference,
            "status": status
        })

        log(
            f"{name:35s} | {metric:12s} | "
            f"reported={reported:.6f} | "
            f"computed={calculated:.6f} | {status}"
        )

# ============================================================
# 7. AMBIGUITY LABEL VERSION COMPARISON
# ============================================================

log("\n7. AMBIGUITY LABEL VERSION COMPARISON")
log("-" * 80)

audit_labels = pd.DataFrame({
    "requirementID": paired.index,
    "projectID": audit_ref["projectID"].values,
    "pilotFlag": audit_ref["pilotFlag"].values,
    "original_Rater1": paired["original_Rater1"].values,
    "original_Rater2": paired["original_Rater2"].values,
    "delayed_Rater1": paired["delayed_Rater1"].values,
    "delayed_Rater2": paired["delayed_Rater2"].values,
    "expert": expert["expert"].values,
    "benchmark_reference": paired["benchmark_reference"].values,
    "expert_artifact_reference": expert["released_label"].values,
    "sample_key_reference": sample["final_isAmbiguous"].values,
    "current_zenodo_reference": audit_ref["isAmbiguous"].values
})

reference_columns = [
    "benchmark_reference",
    "expert_artifact_reference",
    "sample_key_reference",
    "current_zenodo_reference"
]

version_results = []

for column in reference_columns:

    mismatch = audit_labels[column].ne(
        audit_labels["current_zenodo_reference"]
    )

    version_results.append({
        "reference": column,
        "records": len(audit_labels),
        "positive_labels": int(
            audit_labels[column].eq("1").sum()
        ),
        "differences_from_zenodo": int(mismatch.sum())
    })

    log(
        f"{column:28s} | "
        f"positive={audit_labels[column].eq('1').sum()} | "
        f"differences={mismatch.sum()}"
    )

audit_labels["expert_disagrees_with_zenodo"] = (
    audit_labels["expert"].ne(
        audit_labels["current_zenodo_reference"]
    )
)

audit_labels["reference_version_disagreement"] = (
    audit_labels[reference_columns].nunique(axis=1).gt(1)
)

log(
    "Records with reference-version disagreement: "
    f"{audit_labels['reference_version_disagreement'].sum()}"
)

log(
    "Expert disagreements with current Zenodo: "
    f"{audit_labels['expert_disagrees_with_zenodo'].sum()}"
)

# ============================================================
# 8. ORIGINAL REANNOTATION SAMPLE PROVENANCE
# ============================================================

log("\n8. ORIGINAL SAMPLE PROVENANCE")
log("-" * 80)

original_sample = original.loc[paired.index]

sample_checks = {
    "original_Rater1": "Rater1isAmbiguous",
    "original_Rater2": "Rater2isAmbiguous"
}

sample_provenance = []

for sample_column, original_column in sample_checks.items():

    matches = paired[sample_column].eq(
        original_sample[original_column]
    )

    sample_provenance.append({
        "sample_column": sample_column,
        "original_column": original_column,
        "matches": int(matches.sum()),
        "mismatches": int((~matches).sum())
    })

    log(
        f"{sample_column}: "
        f"matches={matches.sum()}, "
        f"mismatches={(~matches).sum()}"
    )

# ============================================================
# 9. COMPARE ORIGINAL REPORTED KAPPA VALUES
# ============================================================

log("\n9. ORIGINAL REPORTED INTER-RATER COMPARISON")
log("-" * 80)

reported_full = read_csv_member(
    REPLICATION,
    "PROMISEpp_OSF_replication_package_2026-07-16/"
    "outputs/inter_rater_reliability/irr_results_full.csv"
)

reported_map = {
    "requirementType": "requirementType",
    "isConforming": "isConforming",
    "isAtomic": "isAtomic",
    "isAmbiguous": "isAmbiguous",
    "hasQualityProperty": "hasQualityProperty"
}

original_reported_comparison = []

reliability_df = pd.DataFrame(RELIABILITY)

for variable, reported_variable in reported_map.items():

    original_result = reliability_df.loc[
        reliability_df["analysis"].eq("original_inter_rater")
        & reliability_df["variable"].eq(variable)
        & reliability_df["scope"].eq("all_matched_records")
    ].iloc[0]

    reported_result = reported_full.loc[
        reported_full["Variable"].eq(reported_variable)
    ].iloc[0]

    reported_kappa = float(reported_result["kappa"])
    computed_kappa = float(original_result["cohen_kappa"])

    difference = computed_kappa - reported_kappa

    original_reported_comparison.append({
        "variable": variable,
        "reported_n": int(reported_result["N"]),
        "recomputed_n": int(original_result["n"]),
        "reported_kappa": reported_kappa,
        "recomputed_kappa": computed_kappa,
        "difference": difference,
        "comparison_status": (
            "NUMERICALLY_CLOSE"
            if abs(difference) <= 0.001
            else "PROTOCOL_OR_VERSION_REVIEW"
        )
    })

    log(
        f"{variable:22s} | "
        f"reported={reported_kappa:.4f} | "
        f"computed={computed_kappa:.4f} | "
        f"delta={difference:+.4f}"
    )

log(
    "\nNumerical differences may reflect different "
    "annotation versions, eligibility rules or preprocessing."
)

# ============================================================
# 10. SAVE OUTPUTS
# ============================================================

tables = {
    "07B_recomputed_reliability.csv":
        reliability_df,

    "07B_original_rater_reconciliation.csv":
        RECONCILIATION,

    "07B_original_rater_disagreements.csv":
        DISAGREEMENTS,

    "07B_reported_metric_verification.csv":
        REPORTED_COMPARISONS,

    "07B_ambiguity_annotation_versions.csv":
        audit_labels,

    "07B_ambiguity_version_summary.csv":
        version_results,

    "07B_sample_provenance_checks.csv":
        sample_provenance,

    "07B_original_reported_kappa_comparison.csv":
        original_reported_comparison
}

for filename, records in tables.items():
    save_table(filename, records)

# ============================================================
# 11. FINAL SUMMARY
# ============================================================

log("\n" + "=" * 80)
log("07B | FINAL RELIABILITY VERIFICATION SUMMARY")
log("=" * 80)

log(f"Matched original records : {len(common_ids)}")
log(f"Original-only records    : {len(only_original)}")
log(f"Text version differences : {(~exact_text_match).sum()}")
log(f"Reliability comparisons  : {len(RELIABILITY)}")
log(f"Original disagreement events: {len(DISAGREEMENTS)}")

metric_matches = sum(
    row["status"] == "MATCH"
    for row in REPORTED_COMPARISONS
)

log(
    f"Reported audit metrics matched: "
    f"{metric_matches}/{len(REPORTED_COMPARISONS)}"
)

log("\nOriginal binary reliability:")

summary = reliability_df.loc[
    reliability_df["analysis"].eq("original_inter_rater")
    & reliability_df["scope"].eq("quality_assessed")
    & reliability_df["variable"].isin([
        "isConforming",
        "isAtomic",
        "isAmbiguous"
    ])
]

log(
    summary[
        ["variable", "n", "agreement", "cohen_kappa", "pabak"]
    ].round(4).to_string(index=False)
)

log("\nAnnotation reliability approval: PENDING REVIEW")
log("Codebook version identity      : UNVERIFIED")
log("Dataset modified               : NO")
log("Records removed from dataset   : 0")
log("Model training                 : NO")
log("Modeling approval              : PENDING")

report_path = (
    REPORT_DIR /
    "07B_independent_reliability_verification_report.txt"
)

log("\nSAVED OUTPUTS")

for path in SAVED + [report_path]:
    log(str(path.relative_to(ROOT)))

log("\n" + "=" * 80)
log("07B | INDEPENDENT RELIABILITY VERIFICATION COMPLETED")
log("=" * 80)

report_path.write_text(
    "\n".join(REPORT) + "\n",
    encoding="utf-8"
)
