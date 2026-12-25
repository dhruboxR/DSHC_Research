from pathlib import Path
from datetime import datetime

import hashlib
import json
import re
import zipfile

import pandas as pd

# ============================================================
# DSHC RESEARCH
# PHASE 3 | CORRECTIVE VALIDATION
# 11B | ANNOTATION EVIDENCE AND VERSION-POLICY REVIEW
# ============================================================

ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"

EXP = ROOT / "dataset/exploration/outputs"
PREP = ROOT / "dataset/preparation/outputs"

TABLE_DIR = PREP / "tables"
REPORT_DIR = PREP / "reports"
VALIDATED_DIR = PREP / "validated"

PROTOCOL_DIR = ROOT / "documentation/experimental_protocol"

SOURCE = EXP / "validated/Promise++_utf8_candidate.csv"

ARCHIVES = [
    ROOT / "replication/Archive.zip",
    ROOT / "replication/replication_package.zip"
]

REPORT = []
SAVED = []
EVIDENCE = []
TESTS = []


def log(message=""):
    print(message)
    REPORT.append(str(message))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def read_csv(path):
    return pd.read_csv(
        path,
        encoding="utf-8",
        dtype=str,
        keep_default_na=False,
        na_filter=False
    )


def save_csv(path, records):

    pd.DataFrame(records).to_csv(
        path,
        index=False,
        encoding="utf-8"
    )

    SAVED.append(path)


def save_json(path, data):

    path.write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    SAVED.append(path)


def check(name, condition):

    passed = bool(condition)

    TESTS.append({
        "test": name,
        "status": "PASS" if passed else "FAIL"
    })

    log(
        f"{name:58s}: "
        f"{'PASS' if passed else 'FAIL'}"
    )

    assert passed, name


log("=" * 80)
log("DSHC RESEARCH")
log("PHASE 3 | CORRECTIVE VALIDATION")
log("11B | ANNOTATION EVIDENCE AND VERSION-POLICY REVIEW")
log("=" * 80)

log(f"Execution time: {datetime.now().isoformat()}")

# ============================================================
# 1. INHERITED ARTIFACT VERIFICATION
# ============================================================

log("\n1. INHERITED ARTIFACT VERIFICATION")
log("-" * 80)

freeze = read_json(
    VALIDATED_DIR /
    "11_candidate_dataset_freeze_manifest.json"
)

readiness = read_json(
    VALIDATED_DIR /
    "11_final_protocol_readiness_manifest.json"
)

correction = read_json(
    VALIDATED_DIR /
    "11A_corrective_integration_manifest.json"
)

annotation = read_json(
    VALIDATED_DIR /
    "01_annotation_semantics_version_manifest.json"
)

source_hash = sha256(SOURCE)

check(
    "Original source checksum",
    source_hash == freeze["source_dataset_sha256"]
)

check(
    "Annotation audit source checksum",
    source_hash == annotation["dataset_sha256"]
)

check(
    "Corrective validation passed",
    correction["all_validation_tests_passed"]
)

check(
    "FB01 and FB02 technically resolved",
    set(correction["technically_resolved_blockers"])
    == {"FB01", "FB02"}
)

verified = set()

for inventory in [
    freeze["snapshot_artifacts"],
    readiness["exported_artifacts"],
    correction["exported_artifacts"]
]:

    for artifact in inventory:

        path = ROOT / artifact["path"]

        if sha256(path) != artifact["sha256"]:

            raise ValueError(
                f"Inherited artifact changed: {path}"
            )

        verified.add(artifact["path"])

log(f"Verified inherited artifacts: {len(verified)}")
log("Inherited artifact integrity: PASS")

# ============================================================
# 2. LOAD ORIGINAL ANNOTATION DOCUMENTATION
# ============================================================

log("\n2. ORIGINAL ANNOTATION DOCUMENTATION")
log("-" * 80)

codebook_path = (
    EXP / "tables/05_original_annotation_codebook.csv"
)

examples_path = (
    EXP / "tables/05_original_coding_examples.csv"
)

codebook = read_csv(codebook_path)
examples = read_csv(examples_path)

log(f"Codebook rules: {len(codebook)}")
log(f"Coding examples: {len(examples)}")

log(f"\nCodebook columns: {list(codebook.columns)}")
log(f"Example columns: {list(examples.columns)}")

check(
    "Codebook contains original decision rules",
    {
        "family",
        "label_or_rule",
        "decision_rule"
    }.issubset(codebook.columns)
)

# ============================================================
# 3. ANNOTATION CONSTRUCT DEFINITIONS
# ============================================================

log("\n3. ANNOTATION CONSTRUCT DEFINITIONS")
log("-" * 80)

DEFINITIONS = {
    "isConforming": {
        "defect_target": "non_conformance",
        "proposed_defect_value": "0",
        "role": "PRIMARY",
        "pattern": (
            r"\bisConforming\b|"
            r"\bconformance\b|"
            r"\bconforming\b|"
            r"\bnon.conformance\b"
        )
    },

    "isAtomic": {
        "defect_target": "non_singularity",
        "proposed_defect_value": "0",
        "role": "SECONDARY_CONDITIONAL",
        "pattern": (
            r"\bisAtomic\b|"
            r"\batomicity\b|"
            r"\batomic\b|"
            r"\bsingularity\b|"
            r"\bsingular\b"
        )
    },

    "isAmbiguous": {
        "defect_target": "ambiguity_cue_present",
        "proposed_defect_value": "1",
        "role": "EXPLORATORY",
        "pattern": (
            r"\bisAmbiguous\b|"
            r"\bambiguity\b|"
            r"\bambiguous\b"
        )
    }
}

semantic_summary = []

for variable, definition in DEFINITIONS.items():

    log(f"\nVARIABLE: {variable}")

    combined = codebook.astype(str).agg(
        " | ".join,
        axis=1
    )

    matched = codebook.loc[
        combined.str.contains(
            definition["pattern"],
            case=False,
            regex=True
        )
    ]

    semantic_summary.append({
        "variable": variable,
        "target": definition["defect_target"],
        "proposed_defect_value": (
            definition["proposed_defect_value"]
        ),
        "research_role": definition["role"],
        "matched_codebook_rows": len(matched),
        "approval": "EVIDENCE_REVIEW_REQUIRED"
    })

    for index, row in matched.iterrows():

        evidence_text = json.dumps(
            row.to_dict(),
            ensure_ascii=False
        )

        EVIDENCE.append({
            "variable": variable,
            "source": str(
                codebook_path.relative_to(ROOT)
            ),
            "location": f"CSV row {index + 2}",
            "evidence_type": "CODEBOOK_RULE",
            "evidence": evidence_text,
            "review_status": "UNREVIEWED"
        })

        log(f"\nRule: {row['label_or_rule']}")
        log(f"Definition: {row['decision_rule']}")

        if "exclusion_or_example" in row.index:
            log(f"Example: {row['exclusion_or_example']}")

    check(
        f"{variable}: relevant codebook evidence available",
        len(matched) > 0
    )

# ============================================================
# 4. ORIGINAL CODING EXAMPLES
# ============================================================

log("\n4. ORIGINAL CODING EXAMPLES")
log("-" * 80)

example_text = examples.astype(str).agg(
    " | ".join,
    axis=1
)

for variable, definition in DEFINITIONS.items():

    matched = examples.loc[
        example_text.str.contains(
            definition["pattern"],
            case=False,
            regex=True
        )
    ]

    log(f"\n{variable}: {len(matched)} related examples")

    for index, row in matched.iterrows():

        text = json.dumps(
            row.to_dict(),
            ensure_ascii=False
        )

        EVIDENCE.append({
            "variable": variable,
            "source": str(
                examples_path.relative_to(ROOT)
            ),
            "location": f"CSV row {index + 2}",
            "evidence_type": "CODING_EXAMPLE",
            "evidence": text,
            "review_status": "UNREVIEWED"
        })

        log(text)

# ============================================================
# 5. SEARCH ORIGINAL ARCHIVE DOCUMENTATION
# ============================================================

log("\n5. ORIGINAL ARCHIVE DOCUMENTATION SEARCH")
log("-" * 80)

TEXT_EXTENSIONS = {
    ".md",
    ".txt",
    ".tex",
    ".rst",
    ".json",
    ".py"
}

POLARITY_PATTERN = re.compile(
    r"\b(?:0|1|true|false|yes|no|"
    r"positive|negative|binary|boolean|"
    r"label|coded|encoded|denotes|indicates)\b",
    re.IGNORECASE
)

archive_inventory = []
archive_evidence_count = 0

for archive in ARCHIVES:

    log(f"\nArchive: {archive.name}")

    with zipfile.ZipFile(archive) as zf:

        check(
            f"{archive.name}: archive integrity",
            zf.testzip() is None
        )

        for member in zf.infolist():

            if member.is_dir():
                continue

            extension = Path(
                member.filename
            ).suffix.lower()

            if extension not in TEXT_EXTENSIONS:
                continue

            if member.file_size > 5_000_000:
                continue

            raw = zf.read(member)

            try:
                text = raw.decode("utf-8-sig")

            except UnicodeDecodeError:
                continue

            lines = text.splitlines()

            archive_inventory.append({
                "archive": archive.name,
                "member": member.filename,
                "bytes": member.file_size,
                "sha256": hashlib.sha256(raw).hexdigest(),
                "lines": len(lines)
            })

            for variable, definition in DEFINITIONS.items():

                topic_pattern = re.compile(
                    definition["pattern"],
                    re.IGNORECASE
                )

                for index, line in enumerate(lines):

                    if not topic_pattern.search(line):
                        continue

                    start = max(0, index - 2)
                    end = min(len(lines), index + 3)

                    context = "\n".join(
                        lines[start:end]
                    )

                    if not POLARITY_PATTERN.search(context):
                        continue

                    # Extremely long lines are unlikely
                    # to provide useful human-readable evidence.
                    if len(context) > 5000:
                        continue

                    EVIDENCE.append({
                        "variable": variable,
                        "source": (
                            f"{archive.name}::"
                            f"{member.filename}"
                        ),
                        "location": (
                            f"Lines {start + 1}-{end}"
                        ),
                        "evidence_type": (
                            "ARCHIVE_POLARITY_CANDIDATE"
                        ),
                        "evidence": context,
                        "review_status": "UNREVIEWED"
                    })

                    archive_evidence_count += 1

log(
    f"\nArchive text files inspected: "
    f"{len(archive_inventory)}"
)

log(
    f"Archive evidence candidates: "
    f"{archive_evidence_count}"
)

# ============================================================
# 6. REVIEW EXISTING SEMANTIC EVIDENCE
# ============================================================

log("\n6. EXISTING SEMANTIC EVIDENCE")
log("-" * 80)

prior_evidence_files = [
    "01_annotation_semantic_definitions.csv",
    "01_annotation_semantic_evidence.csv",
    "01_original_coding_example_evidence.csv",
    "01_codebook_source_checksum_inventory.csv",
    "01_revision_rationale_evidence.csv"
]

for filename in prior_evidence_files:

    path = TABLE_DIR / filename

    if not path.exists():

        log(f"Unavailable: {filename}")
        continue

    table = read_csv(path)

    log(
        f"\n{filename} | "
        f"Rows={len(table)}"
    )

    log(f"Columns: {list(table.columns)}")

    combined = table.astype(str).agg(
        " | ".join,
        axis=1
    )

    for variable, definition in DEFINITIONS.items():

        matched = table.loc[
            combined.str.contains(
                definition["pattern"],
                regex=True,
                case=False
            )
        ]

        for index, row in matched.iterrows():

            EVIDENCE.append({
                "variable": variable,
                "source": str(path.relative_to(ROOT)),
                "location": f"CSV row {index + 2}",
                "evidence_type": "PRIOR_AUDIT_EVIDENCE",
                "evidence": json.dumps(
                    row.to_dict(),
                    ensure_ascii=False
                ),
                "review_status": "UNREVIEWED"
            })

# ============================================================
# 7. ANNOTATION VERSION AND RELIABILITY REVIEW
# ============================================================

log("\n7. ANNOTATION VERSION AND RELIABILITY REVIEW")
log("-" * 80)

reliability = read_csv(
    EXP / "tables/07B_recomputed_reliability.csv"
)

reliability_subset = reliability.loc[
    reliability["analysis"].eq("original_inter_rater")
    & reliability["scope"].eq("product_quality_nonpilot")
    & reliability["variable"].isin(DEFINITIONS)
].copy()

log("\nOriginal inter-rater reliability:")

log(
    reliability_subset[
        ["variable", "cohen_kappa"]
    ].to_string(index=False)
)

log(
    "\nOriginal inter-rater reliability must not "
    "be attributed directly to revised released labels."
)

primary = read_csv(
    VALIDATED_DIR /
    "04_primary_population_retained.csv"
)

provenance = read_csv(
    EXP / "tables/08_requirement_provenance_profile.csv"
)

aligned = primary.merge(
    provenance,
    on=["requirementID", "projectID"],
    validate="one_to_one",
    suffixes=("", "_audit")
)

check(
    "Primary provenance alignment",
    len(aligned) == 1726
)


def parse_boolean(series):

    values = series.str.strip().str.lower()

    if not values.isin(["true", "false"]).all():

        raise ValueError(
            f"Invalid Boolean column: {series.name}"
        )

    return values.eq("true")


version_summary = []

for variable, definition in DEFINITIONS.items():

    agreed = parse_boolean(
        aligned[f"{variable}_agrees_both"]
    )

    revised = parse_boolean(
        aligned[f"{variable}_consensus_revised"]
    )

    text_changed = parse_boolean(
        aligned["text_changed"]
    )

    original_consensus = agreed | revised

    stable = agreed & ~text_changed

    defect_positive = aligned[variable].eq(
        definition["proposed_defect_value"]
    )

    check(
        f"{variable}: raw values are binary",
        aligned[variable].isin(["0", "1"]).all()
    )

    check(
        f"{variable}: consensus flags mutually exclusive",
        not (agreed & revised).any()
    )

    result = {
        "variable": variable,

        "records": len(aligned),

        "proposed_defect_value": (
            definition["proposed_defect_value"]
        ),

        "provisional_positive_records": int(
            defect_positive.sum()
        ),

        "provisional_negative_records": int(
            (~defect_positive).sum()
        ),

        "original_consensus_records": int(
            original_consensus.sum()
        ),

        "consensus_preserved": int(
            agreed.sum()
        ),

        "consensus_revised": int(
            revised.sum()
        ),

        "consensus_revision_pct": (
            float(
                100 * revised.sum()
                / original_consensus.sum()
            )
            if original_consensus.any()
            else None
        ),

        "unchanged_consensus_preserved": int(
            stable.sum()
        ),

        "revised_unchanged_text": int(
            (revised & ~text_changed).sum()
        ),

        "projects_with_consensus_revision": int(
            aligned.loc[
                revised, "projectID"
            ].nunique()
        )
    }

    version_summary.append(result)

version_df = pd.DataFrame(version_summary)

log(
    version_df.round(4)
    .to_string(index=False)
)

check(
    "Conformance consensus revision reconciliation",
    version_df.loc[
        version_df["variable"].eq("isConforming"),
        "consensus_revised"
    ].iloc[0] == 28
)

check(
    "Singularity consensus revision reconciliation",
    version_df.loc[
        version_df["variable"].eq("isAtomic"),
        "consensus_revised"
    ].iloc[0] == 525
)

check(
    "Ambiguity consensus revision reconciliation",
    version_df.loc[
        version_df["variable"].eq("isAmbiguous"),
        "consensus_revised"
    ].iloc[0] == 25
)

# ============================================================
# 8. AMBIGUITY REFERENCE-VERSION REVIEW
# ============================================================

log("\n8. AMBIGUITY REFERENCE-VERSION REVIEW")
log("-" * 80)

ambiguity_summary = read_csv(
    EXP / "tables/07B_ambiguity_version_summary.csv"
)

ambiguity_records = read_csv(
    EXP / "tables/07B_ambiguity_annotation_versions.csv"
)

log(f"Ambiguity audit records: {len(ambiguity_records)}")

log("\nAvailable ambiguity reference comparisons:")

log(ambiguity_summary.to_string(index=False))

log(
    "\nAmbiguity cue annotations are not equivalent "
    "to independently established semantic ambiguity."
)

# ============================================================
# 9. CODEBOOK SOURCE IDENTITY REVIEW
# ============================================================

log("\n9. CODEBOOK SOURCE IDENTITY REVIEW")
log("-" * 80)

checksum_inventory = read_csv(
    TABLE_DIR /
    "01_codebook_source_checksum_inventory.csv"
)

log(
    f"Previously inspected checksum candidates: "
    f"{len(checksum_inventory)}"
)

log(
    "Previously recorded exact codebook checksum matches: "
    f"{annotation['codebook_checksum_matches']}"
)

codebook_manifests = []

for archive in ARCHIVES:

    with zipfile.ZipFile(archive) as zf:

        for member in zf.namelist():

            normalized = member.lower()

            if not normalized.endswith(
                "annotation_codebook/manifest.json"
            ):
                continue

            content = json.loads(
                zf.read(member).decode("utf-8-sig")
            )

            recorded_hash = content.get(
                "dataset_sha256"
            )

            result = {
                "archive": archive.name,
                "member": member,
                "recorded_dataset_sha256": recorded_hash,
                "matches_validated_source": (
                    recorded_hash == source_hash
                ),
                "manifest": content
            }

            codebook_manifests.append(result)

            log(f"\nManifest: {archive.name}::{member}")
            log(f"Recorded dataset SHA-256: {recorded_hash}")
            log(f"Validated source SHA-256: {source_hash}")
            log(
                "Exact match: "
                f"{result['matches_validated_source']}"
            )

check(
    "At least one original codebook manifest recovered",
    len(codebook_manifests) > 0
)

log(
    "\nA codebook hash mismatch does not establish "
    "that its annotation definitions are incorrect."
)

log(
    "However, exact codebook-to-release identity "
    "cannot be claimed without matching evidence."
)

# ============================================================
# 10. CONSOLIDATE EVIDENCE REGISTER
# ============================================================

log("\n10. CONSOLIDATE EVIDENCE REGISTER")
log("-" * 80)

evidence_df = pd.DataFrame(EVIDENCE)

evidence_df = evidence_df.drop_duplicates(
    subset=[
        "variable",
        "source",
        "location",
        "evidence"
    ]
).reset_index(drop=True)

evidence_df.insert(
    0,
    "evidence_id",
    [
        f"AE{index:05d}"
        for index in range(
            1, len(evidence_df) + 1
        )
    ]
)

log(
    evidence_df.groupby(
        ["variable", "evidence_type"]
    ).size().to_string()
)

log(f"\nUnique evidence candidates: {len(evidence_df)}")

# ============================================================
# 11. PRIORITIZE DIRECT NUMERICAL POLARITY EVIDENCE
# ============================================================

log("\n11. NUMERICAL POLARITY EVIDENCE CANDIDATES")
log("-" * 80)

# These rules prioritize evidence for manual inspection.
# They do not automatically approve annotation semantics.

DIRECT_PATTERNS = [
    re.compile(
        r"\b(?:isConforming|isAtomic|isAmbiguous)"
        r"\b[^\n]{0,80}(?:==|=|:)\s*[01]\b",
        re.IGNORECASE
    ),

    re.compile(
        r"\b(?:label|value|code|class)\s*[01]\b",
        re.IGNORECASE
    ),

    re.compile(
        r"\b[01]\s*(?:=|:|means|denotes|indicates)"
        r"\s*[^\n]{1,100}",
        re.IGNORECASE
    ),

    re.compile(
        r"\b(?:coded|encoded|labelled|labeled|"
        r"assigned|marked)\s+(?:as\s+)?[01]\b",
        re.IGNORECASE
    )
]


def priority_score(row):

    text = row["evidence"]

    score = sum(
        bool(pattern.search(text))
        for pattern in DIRECT_PATTERNS
    )

    if row["evidence_type"] in {
        "CODEBOOK_RULE",
        "CODING_EXAMPLE"
    }:

        score += 2

    if re.search(
        r"non.conforming|non.atomic|"
        r"non.singular|non.ambiguous|"
        r"unambiguous",
        text,
        re.IGNORECASE
    ):

        score += 1

    return score


evidence_df["review_priority_score"] = (
    evidence_df.apply(
        priority_score,
        axis=1
    )
)

prioritized = evidence_df.sort_values(
    [
        "variable",
        "review_priority_score",
        "evidence_id"
    ],
    ascending=[True, False, True]
)

for variable in DEFINITIONS:

    log(f"\nPRIORITY EVIDENCE: {variable}")
    log("-" * 80)

    candidates = prioritized.loc[
        prioritized["variable"].eq(variable)
        & prioritized["review_priority_score"].gt(0)
    ].head(12)

    for _, row in candidates.iterrows():

        log(
            f"\n{row['evidence_id']} | "
            f"Priority={row['review_priority_score']}"
        )

        log(f"Source: {row['source']}")
        log(f"Location: {row['location']}")
        log(row["evidence"])

# ============================================================
# 12. PROPOSE ANNOTATION SOURCE POLICY
# ============================================================

log("\n12. PROPOSED ANNOTATION SOURCE POLICY")
log("-" * 80)

SOURCE_POLICY = [
    {
        "annotation_source": (
            "Validated current released dataset"
        ),
        "role": "PRIMARY_REFERENCE",
        "decision": "PRESERVE",
        "restriction": (
            "Interpret results relative to the "
            "released annotation constructs."
        )
    },

    {
        "annotation_source": "Original rater annotations",
        "role": "HISTORICAL_SENSITIVITY",
        "decision": "RETAIN_SEPARATELY",
        "restriction": (
            "Do not substitute original labels for "
            "released labels without a distinct experiment."
        )
    },

    {
        "annotation_source": (
            "Original consensus-preserved subset"
        ),
        "role": "SENSITIVITY_POPULATION",
        "decision": "RETAIN",
        "restriction": (
            "Historical agreement does not establish "
            "independently verified correctness."
        )
    },

    {
        "annotation_source": (
            "Unchanged text and preserved consensus"
        ),
        "role": "VERSION_STABILITY_SENSITIVITY",
        "decision": "RETAIN",
        "restriction": (
            "Selection may favor easier or more "
            "consistently annotated requirements."
        )
    },

    {
        "annotation_source": "Expert ambiguity annotations",
        "role": "REFERENCE_VERSION_AUDIT",
        "decision": "KEEP_SEPARATE",
        "restriction": (
            "Do not combine incompatible reference "
            "versions into a single reliability estimate."
        )
    },

    {
        "annotation_source": "Archived annotation codebook",
        "role": "SEMANTIC_DOCUMENTATION",
        "decision": "CONDITIONAL_USE",
        "restriction": (
            "Document the unmatched dataset checksum."
        )
    }
]

for item in SOURCE_POLICY:

    log(
        f"{item['annotation_source']:45s} | "
        f"{item['decision']}"
    )

DEFECT_POLICY = [
    {
        "target": "non_conformance",
        "role": "PRIMARY_CANDIDATE",
        "mandatory_sensitivity": (
            "Unchanged text and preserved original consensus"
        ),
        "restriction": (
            "Primary use requires explicit polarity approval."
        )
    },

    {
        "target": "non_singularity",
        "role": "SECONDARY_CONDITIONAL",
        "mandatory_sensitivity": (
            "Released versus consensus-preserved populations"
        ),
        "restriction": (
            "Extensive consensus revisions prevent "
            "direct transfer of original reliability estimates."
        )
    },

    {
        "target": "ambiguity_cue_present",
        "role": "EXPLORATORY",
        "mandatory_sensitivity": (
            "Reference-version and preserved-consensus analysis"
        ),
        "restriction": (
            "Use ambiguity cue terminology and "
            "report annotation uncertainty."
        )
    }
]

# ============================================================
# 13. CREATE EVIDENCE APPROVAL REGISTER
# ============================================================

log("\n13. EVIDENCE APPROVAL REGISTER")
log("-" * 80)

approval_register = []

for variable, definition in DEFINITIONS.items():

    subset = prioritized.loc[
        prioritized["variable"].eq(variable)
    ]

    approval_register.append({
        "variable": variable,

        "defect_target": definition["defect_target"],

        "proposed_defect_value": (
            definition["proposed_defect_value"]
        ),

        "evidence_candidates": len(subset),

        "priority_evidence_candidates": int(
            subset["review_priority_score"].gt(0).sum()
        ),

        "accepted_evidence_ids": "",

        "approved_defect_value": "",

        "approval_rationale": "",

        "status": "PENDING_EXPLICIT_REVIEW"
    })

approval_df = pd.DataFrame(
    approval_register
)

log(
    approval_df[
        [
            "variable",
            "proposed_defect_value",
            "evidence_candidates",
            "status"
        ]
    ].to_string(index=False)
)

log(
    "\nNumerical encoding consistency does not "
    "establish semantic polarity."
)

log(
    "No annotation approval is granted automatically."
)

# ============================================================
# 14. REMAINING BLOCKER REGISTER
# ============================================================

log("\n14. REMAINING BLOCKER REGISTER")
log("-" * 80)

blockers = read_csv(
    TABLE_DIR /
    "11A_updated_blocker_register.csv"
)

blocker_status = {
    "FB01": "TECHNICALLY_RESOLVED",
    "FB02": "TECHNICALLY_RESOLVED",
    "FB03": "EVIDENCE_COLLECTED_REVIEW_PENDING",
    "FB04": "VERSION_POLICY_PROPOSED",
    "FB05": "OPEN"
}

blockers["review_status_11B"] = (
    blockers["blocker_id"].map(
        blocker_status
    )
)

check(
    "All blocker identifiers reconciled",
    blockers["review_status_11B"].notna().all()
)

log(
    blockers[
        [
            "blocker_id",
            "issue",
            "review_status_11B"
        ]
    ].to_string(index=False)
)

# ============================================================
# 15. HISTORICAL ARTIFACT PRESERVATION
# ============================================================

log("\n15. HISTORICAL ARTIFACT PRESERVATION")
log("-" * 80)

for inventory in [
    freeze["snapshot_artifacts"],
    readiness["exported_artifacts"],
    correction["exported_artifacts"]
]:

    for artifact in inventory:

        assert sha256(
            ROOT / artifact["path"]
        ) == artifact["sha256"]

check(
    "Historical artifacts unchanged",
    True
)

check(
    "Source dataset unchanged",
    sha256(SOURCE) == source_hash
)

# ============================================================
# 16. SAVE ANNOTATION REVIEW ARTIFACTS
# ============================================================

log("\n16. SAVE ANNOTATION REVIEW ARTIFACTS")
log("-" * 80)

tables = {
    "11B_annotation_evidence_register.csv":
        prioritized,

    "11B_annotation_semantic_summary.csv":
        semantic_summary,

    "11B_archive_document_inventory.csv":
        archive_inventory,

    "11B_annotation_version_summary.csv":
        version_df,

    "11B_annotation_source_policy.csv":
        SOURCE_POLICY,

    "11B_defect_research_policy.csv":
        DEFECT_POLICY,

    "11B_annotation_approval_register.csv":
        approval_df,

    "11B_updated_blocker_register.csv":
        blockers,

    "11B_validation_tests.csv":
        TESTS
}

for filename, records in tables.items():

    save_csv(
        TABLE_DIR / filename,
        records
    )

save_json(
    VALIDATED_DIR /
    "11B_codebook_manifest_evidence.json",
    codebook_manifests
)

policy = {
    "research_name": "DSHC",

    "source_dataset_sha256": source_hash,

    "primary_annotation_source": (
        "Validated current released dataset"
    ),

    "source_policy": SOURCE_POLICY,

    "defect_policy": DEFECT_POLICY,

    "original_rater_reliability_transferred_to_release": False,

    "codebook_release_identity_established": False,

    "historical_consensus_is_verified_ground_truth": False,

    "annotation_values_modified": False,

    "annotation_version_policy_finalized": False,

    "binary_polarities_approved": False
}

save_json(
    VALIDATED_DIR /
    "11B_proposed_annotation_version_policy.json",
    policy
)

# ============================================================
# 17. ANNOTATION REVIEW DOCUMENT
# ============================================================

protocol_path = (
    PROTOCOL_DIR /
    "11B_annotation_evidence_and_version_review.md"
)

protocol_path.write_text(
    """# DSHC Research
## Annotation Evidence and Version-Policy Review

Status: Evidence collected; explicit approval pending.

### Proposed defect encodings

- Non-conformance: isConforming = 0.
- Non-singularity: isAtomic = 0.
- Ambiguity cue presence: isAmbiguous = 1.

Numerical polarity requires documentary evidence.
Encoding reconstruction alone is insufficient.

### Primary annotation source

Preserve the current released annotations.

Keep original rater and expert ambiguity annotations
as separate historical reference versions.

### Research roles

Non-conformance remains the primary defect candidate.

Non-singularity remains secondary because substantial
original consensus annotations were subsequently revised.

Ambiguity cue prediction remains exploratory because
of annotation reliability and reference-version limitations.

### Mandatory limitations

Original inter-rater reliability does not establish
the reliability of subsequently revised annotations.

An unmatched codebook checksum prevents a claim of
verified codebook-to-release identity.

Consensus-preserved subsets are sensitivity populations,
not independently established gold standards.

### Approval requirements

Review the numerical polarity evidence register.
Record accepted evidence identifiers and rationale.
Approve the version-specific annotation policy.

Scientific approval and dataset freeze remain pending.
No model training has been performed.
""",
    encoding="utf-8"
)

SAVED.append(protocol_path)

# ============================================================
# 18. ANNOTATION REVIEW MANIFEST
# ============================================================

manifest = {
    "research_name": "DSHC",

    "phase": 3,

    "script": "11B",

    "created_at": datetime.now().isoformat(),

    "source_dataset_sha256": source_hash,

    "inherited_snapshot_sha256": freeze[
        "snapshot_inventory_sha256"
    ],

    "verified_inherited_artifacts": len(verified),

    "annotation_variables_reviewed": len(DEFINITIONS),

    "annotation_evidence_candidates": len(prioritized),

    "archive_documents_inspected": len(
        archive_inventory
    ),

    "archive_evidence_candidates": (
        archive_evidence_count
    ),

    "validation_tests": len(TESTS),

    "all_validation_tests_passed": all(
        item["status"] == "PASS"
        for item in TESTS
    ),

    "polarity_evidence_collected": True,

    "polarity_manual_review_completed": False,

    "annotation_version_policy_proposed": True,

    "binary_polarities_approved": False,

    "annotation_version_policy_finalized": False,

    "historical_artifacts_preserved": True,

    "technically_resolved_blockers": [
        "FB01", "FB02"
    ],

    "remaining_blockers": [
        "FB03", "FB04", "FB05"
    ],

    "dataset_frozen": False,

    "experimental_protocol_finalized": False,

    "modeling_approved": False,

    "model_training_performed": False,

    "records_removed": 0,

    "labels_modified": 0,

    "exported_artifacts": [
        {
            "path": str(path.relative_to(ROOT)),
            "sha256": sha256(path)
        }
        for path in SAVED
    ]
}

manifest_path = (
    VALIDATED_DIR /
    "11B_annotation_evidence_policy_manifest.json"
)

save_json(
    manifest_path,
    manifest
)

# ============================================================
# 19. FINAL SUMMARY
# ============================================================

log("\n" + "=" * 80)
log("11B | FINAL ANNOTATION EVIDENCE REVIEW SUMMARY")
log("=" * 80)

log(f"Verified inherited artifacts : {len(verified)}")
log(f"Annotation variables         : {len(DEFINITIONS)}")
log(f"Evidence candidates          : {len(prioritized)}")
log(f"Archive documents inspected  : {len(archive_inventory)}")
log(f"Validation tests             : {len(TESTS)}")
log(f"Passed validation tests      : {len(TESTS)}")

log("\nANNOTATION VERSION SUMMARY")

log(
    version_df[
        [
            "variable",
            "consensus_preserved",
            "consensus_revised",
            "consensus_revision_pct",
            "unchanged_consensus_preserved"
        ]
    ].round(4).to_string(index=False)
)

log("\nRESEARCH STATUS")

log("Annotation evidence collection : COMPLETED")
log("Historical version review      : COMPLETED")
log("Version-specific source policy : PROPOSED")
log("Original artifact preservation : PASS")
log("Binary polarity approval       : PENDING")
log("Annotation-version approval    : PENDING")
log("Scientific protocol approval   : PENDING")
log("Dataset freeze                 : PENDING")
log("Modeling approval              : PENDING")
log("Model training                 : NO")
log("Records removed                : 0")
log("Labels modified                : 0")

log("\nSAVED OUTPUTS")
log("-" * 80)

for path in SAVED:

    log(str(path.relative_to(ROOT)))

report_path = (
    REPORT_DIR /
    "11B_annotation_evidence_policy_review_report.txt"
)

log(str(report_path.relative_to(ROOT)))

log("\n" + "=" * 80)
log("11B | ANNOTATION EVIDENCE REVIEW COMPLETED")
log("=" * 80)

report_path.write_text(
    "\n".join(REPORT) + "\n",
    encoding="utf-8"
)
