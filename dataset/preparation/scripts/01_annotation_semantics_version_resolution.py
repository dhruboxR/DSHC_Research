from pathlib import Path
from datetime import datetime
from io import BytesIO
from collections import defaultdict

import hashlib
import json
import zipfile
import re

import pandas as pd
import numpy as np

from sklearn.metrics import cohen_kappa_score

# ============================================================
# DSHC RESEARCH
# PHASE 3 | DATASET PREPARATION
# 01 | ANNOTATION SEMANTICS AND SOURCE-VERSION RESOLUTION
# ============================================================

ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"

EXP = ROOT / "dataset/exploration/outputs"
PREP = ROOT / "dataset/preparation/outputs"

REPORT_DIR = PREP / "reports"
TABLE_DIR = PREP / "tables"
VALIDATED_DIR = PREP / "validated"

DATASET = EXP / "validated/Promise++_utf8_candidate.csv"

INITIALIZATION = (
    VALIDATED_DIR / "00_phase3_initialization_manifest.json"
)

CODEBOOK = EXP / "tables/05_original_annotation_codebook.csv"

EXAMPLES = EXP / "tables/05_original_coding_examples.csv"

PROVENANCE = EXP / "tables/08_requirement_provenance_profile.csv"

AMBIGUITY_AUDIT = (
    EXP / "tables/07B_ambiguity_annotation_versions.csv"
)

ARCHIVE = ROOT / "replication/Archive.zip"
REPLICATION = ROOT / "replication/replication_package.zip"

REPORT = []
SAVED = []
ISSUES = []


def log(message=""):
    print(message)
    REPORT.append(str(message))


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def read_csv(path):

    return pd.read_csv(
        path,
        encoding="utf-8-sig",
        dtype=str,
        keep_default_na=False,
        na_filter=False
    )


def save_table(filename, records):

    path = TABLE_DIR / filename

    table = (
        records
        if isinstance(records, pd.DataFrame)
        else pd.DataFrame(records)
    )

    table.to_csv(
        path,
        index=False,
        encoding="utf-8"
    )

    SAVED.append(path)


def register_issue(issue_id, description, status, action):

    ISSUES.append({
        "issue_id": issue_id,
        "description": description,
        "status": status,
        "required_action": action
    })


def read_member(archive_path, member_path):

    with zipfile.ZipFile(archive_path) as archive:

        members = [
            item
            for item in archive.infolist()
            if item.filename == member_path
        ]

        if not members:
            raise FileNotFoundError(member_path)

        copies = [
            archive.read(item)
            for item in members
        ]

        if len({
            sha256(data) for data in copies
        }) != 1:

            raise ValueError(
                f"Conflicting archive copies: {member_path}"
            )

        return copies[0]


def normalize_text(value):

    return re.sub(
        r"\s+", " ", value
    ).strip()


def canonical_labels(value):

    return "; ".join(sorted({
        token.strip()
        for token in value.split(";")
        if token.strip()
    }))


def safe_kappa(a, b):

    if len(a) == 0:
        return np.nan

    if len(set(a) | set(b)) < 2:
        return np.nan

    return float(cohen_kappa_score(a, b))


log("=" * 80)
log("DSHC RESEARCH")
log("PHASE 3 | DATASET PREPARATION")
log("01 | ANNOTATION SEMANTICS AND SOURCE-VERSION RESOLUTION")
log("=" * 80)

log(f"Execution time: {datetime.now().isoformat()}")

# ============================================================
# 1. INHERITED ARTIFACT INTEGRITY
# ============================================================

log("\n1. INHERITED ARTIFACT INTEGRITY")
log("-" * 80)

initialization = json.loads(
    INITIALIZATION.read_text(encoding="utf-8")
)

assert initialization["workspace_validated"] is True
assert initialization["modeling_approved"] is False

for artifact in initialization["source_inventory"]:

    path = ROOT / artifact["path"]

    if not path.is_file():
        raise FileNotFoundError(path)

    actual = sha256(path.read_bytes())

    if actual != artifact["sha256"]:

        raise ValueError(
            f"Source artifact changed: {path}"
        )

log(
    "Inherited artifacts verified: "
    f"{len(initialization['source_inventory'])}"
)

dataset_hash = sha256(DATASET.read_bytes())

assert dataset_hash == initialization[
    "source_dataset_sha256"
]

df = read_csv(DATASET)
codebook = read_csv(CODEBOOK)
examples = read_csv(EXAMPLES)
provenance = read_csv(PROVENANCE)

assert len(df) == 3650
assert df["requirementID"].is_unique
assert provenance["requirementID"].is_unique

log("Dataset checksum: PASS")

# ============================================================
# 2. RESEARCH POPULATIONS
# ============================================================

quality_columns = [
    "isConforming",
    "isAtomic",
    "isAmbiguous"
]

df["quality_assessed"] = df[
    quality_columns
].isin(["0", "1"]).all(axis=1)

df["pilot"] = df["pilotFlag"].eq("1")

df["product_quality"] = (
    df["subCharacteristic"].str.strip().ne("")
)

quality = df.loc[
    df["quality_assessed"]
].copy()

candidate = df.loc[
    df["quality_assessed"]
    & df["product_quality"]
    & ~df["pilot"]
].copy()

assert len(quality) == 3479
assert len(candidate) == 1726

log("\n2. RESEARCH POPULATIONS")
log("-" * 80)

log(f"Full dataset: {len(df)}")
log(f"Quality assessed: {len(quality)}")
log(f"Candidate population: {len(candidate)}")

# ============================================================
# 3. EXPLICIT ANNOTATION SEMANTIC EVIDENCE
# ============================================================

log("\n3. ANNOTATION SEMANTIC EVIDENCE")
log("-" * 80)

SEMANTIC_DEFINITIONS = {
    "isConforming": {
        "positive_property_value": "1",
        "defect_value": "0",
        "derived_target": "non_conformance",
        "interpretation": (
            "Failure to satisfy the authors' "
            "syntactic conformance criteria"
        ),
        "candidate_role": "PRIMARY"
    },

    "isAtomic": {
        "positive_property_value": "1",
        "defect_value": "0",
        "derived_target": "non_singularity",
        "interpretation": (
            "Multiple independently implementable "
            "or verifiable obligations"
        ),
        "candidate_role": "SECONDARY_CONDITIONAL"
    },

    "isAmbiguous": {
        "positive_property_value": "0",
        "defect_value": "1",
        "derived_target": "ambiguity_cue_present",
        "interpretation": (
            "Presence of an ambiguity indicator "
            "under the authors' annotation protocol"
        ),
        "candidate_role": "EXPLORATORY"
    }
}

semantic_evidence = []
semantic_results = []

for variable, config in SEMANTIC_DEFINITIONS.items():

    if variable == "isAmbiguous":

        rules = codebook.loc[
            codebook["family"].str.strip().eq(
                "ambiguity_cue"
            )
            | codebook["label_or_rule"].str.strip().eq(
                variable
            )
        ]

    else:

        rules = codebook.loc[
            codebook["label_or_rule"].str.strip().eq(
                variable
            )
        ]

    if rules.empty:

        raise ValueError(
            f"No codebook evidence for {variable}"
        )

    log(f"\nVariable: {variable}")

    for index, row in rules.iterrows():

        semantic_evidence.append({
            "variable": variable,
            "codebook_row": int(index) + 1,
            "family": row["family"],
            "label_or_rule": row["label_or_rule"],
            "decision_rule": row["decision_rule"],
            "exclusion_or_example": (
                row["exclusion_or_example"]
            )
        })

        log(f"Rule: {row['label_or_rule']}")
        log(f"Definition: {row['decision_rule']}")
        log(f"Example: {row['exclusion_or_example']}")

    if variable == "isAmbiguous":

        definitions = " ".join(
            rules["decision_rule"]
        ).lower()

        polarity_evidence_present = (
            bool(re.search(
                r"label\s+1", definitions
            ))
            and bool(re.search(
                r"label\s+0", definitions
            ))
        )

        status = (
            "EXPLICIT_POLARITY_EVIDENCE"
            if polarity_evidence_present
            else "REVIEW_REQUIRED"
        )

    else:

        # Positive and negative rule definitions are
        # available, but their numerical mapping must
        # be checked against the original coding evidence.

        status = "RULE_DEFINITION_VERIFIED_POLARITY_REVIEW"

    positive = candidate[variable].eq(
        config["defect_value"]
    )

    semantic_results.append({
        "source_variable": variable,
        **config,
        "candidate_records": len(candidate),
        "defect_records": int(positive.sum()),
        "nondefect_records": int((~positive).sum()),
        "defect_pct": 100 * positive.mean(),
        "positive_projects": candidate.loc[
            positive, "projectID"
        ].nunique(),
        "negative_projects": candidate.loc[
            ~positive, "projectID"
        ].nunique(),
        "semantic_status": status
    })

    log(f"Proposed defect value: {config['defect_value']}")
    log(f"Semantic evidence status: {status}")

semantic_df = pd.DataFrame(semantic_results)

log("\nProposed target definitions:")

log(
    semantic_df[
        [
            "source_variable",
            "derived_target",
            "defect_value",
            "defect_records",
            "defect_pct",
            "candidate_role",
            "semantic_status"
        ]
    ].round(4).to_string(index=False)
)

# ============================================================
# 4. ORIGINAL CODING EXAMPLE INSPECTION
# ============================================================

log("\n4. ORIGINAL CODING EXAMPLE INSPECTION")
log("-" * 80)

log(f"Coding examples: {len(examples)}")
log(f"Columns: {list(examples.columns)}")

example_matches = []

for index, row in examples.iterrows():

    content = " | ".join(
        str(value) for value in row.values
    )

    matched_topics = []

    for variable, pattern in {
        "isConforming": r"conform|mandatory modal",
        "isAtomic": r"atomic|singular|obligation",
        "isAmbiguous": r"ambigu|vague|subjective"
    }.items():

        if re.search(
            pattern,
            content,
            flags=re.IGNORECASE
        ):

            matched_topics.append(variable)

    if not matched_topics:
        continue

    example_matches.append({
        "example_row": int(index) + 1,
        "matched_topics": "; ".join(matched_topics),
        "source_evidence": content
    })

    log(f"\nExample {index + 1}")
    log(content)

log(
    f"\nMatched quality coding examples: "
    f"{len(example_matches)}"
)

# ============================================================
# 5. CODEBOOK DATASET CHECKSUM INVESTIGATION
# ============================================================

log("\n5. CODEBOOK SOURCE CHECKSUM INVESTIGATION")
log("-" * 80)

codebook_manifest = json.loads(
    read_member(
        ARCHIVE,
        "annotation_codebook/manifest.json"
    ).decode("utf-8-sig")
)

expected_hash = codebook_manifest.get(
    "dataset_sha256", ""
)

if not re.fullmatch(
    r"[a-fA-F0-9]{64}",
    expected_hash
):

    raise ValueError(
        "Codebook dataset checksum missing or invalid."
    )

expected_hash = expected_hash.lower()

log(f"Codebook dataset SHA-256: {expected_hash}")

hash_inventory = []

# Search available local CSV files, without changing them.

for folder in [
    ROOT / "dataset/raw",
    EXP / "validated"
]:

    for path in sorted(folder.rglob("*.csv")):

        actual = sha256(path.read_bytes())

        hash_inventory.append({
            "source": str(path.relative_to(ROOT)),
            "sha256": actual,
            "matches_codebook": actual == expected_hash
        })

# Search archived CSV files and parquet/xlsx data artifacts.

for archive_path in [ARCHIVE, REPLICATION]:

    with zipfile.ZipFile(archive_path) as archive:

        seen = set()

        for member in archive.infolist():

            if member.is_dir():
                continue

            name = member.filename

            if (
                "__MACOSX" in name
                or Path(name).name.startswith("._")
            ):
                continue

            if Path(name).suffix.lower() not in {
                ".csv", ".xlsx", ".parquet", ".arff"
            }:
                continue

            data = archive.read(member)
            actual = sha256(data)

            key = (name, actual)

            if key in seen:
                continue

            seen.add(key)

            hash_inventory.append({
                "source": (
                    f"{archive_path.name}::{name}"
                ),
                "sha256": actual,
                "matches_codebook": (
                    actual == expected_hash
                )
            })

hash_df = pd.DataFrame(hash_inventory)

hash_matches = hash_df.loc[
    hash_df["matches_codebook"]
]

log(f"Candidate files checked: {len(hash_df)}")
log(f"Exact checksum matches: {len(hash_matches)}")

if hash_matches.empty:

    register_issue(
        "V01",
        "Codebook source checksum remains unmatched.",
        "UNRESOLVED_DOCUMENTED",
        "Preserve provenance and restrict claims "
        "about complete dataset-version equivalence."
    )

    log("Codebook source identity: UNVERIFIED")

else:

    log(hash_matches.to_string(index=False))
    log("Codebook source checksum: MATCH FOUND")

    log(
        "A matching source still requires "
        "record-level compatibility analysis."
    )

# ============================================================
# 6. ORIGINAL RATER VERSION RECONCILIATION
# ============================================================

log("\n6. ORIGINAL RATER VERSION RECONCILIATION")
log("-" * 80)

original_bytes = read_member(
    ARCHIVE,
    "outputs/intra_rater_reliability/inputs/"
    "original_rater_annotations.csv"
)

original = pd.read_csv(
    BytesIO(original_bytes),
    encoding="utf-8-sig",
    dtype=str,
    keep_default_na=False,
    na_filter=False
)

assert original["RequirementID"].is_unique

original = original.set_index("RequirementID")
released = df.set_index("requirementID")

common_ids = released.index.intersection(
    original.index
)

assert len(common_ids) == 3650

original_only = original.index.difference(
    released.index
)

original = original.loc[common_ids]
released = released.loc[common_ids]

assert original["ProjectID"].eq(
    released["projectID"]
).all()

text_changed = original["RequirementText"].ne(
    released["requirementText"]
)

normalized_text_changed = (
    original["RequirementText"].apply(normalize_text)
    .ne(
        released["requirementText"].apply(
            normalize_text
        )
    )
)

log(f"Matched requirements: {len(common_ids)}")
log(f"Original-only IDs: {list(original_only)}")
log(f"Exact text differences: {text_changed.sum()}")
log(
    "Normalized text differences: "
    f"{normalized_text_changed.sum()}"
)

register_issue(
    "V02",
    "Original and released requirement text versions differ.",
    "DOCUMENTED",
    "Use released text as the main source and "
    "unchanged-text sensitivity populations."
)

# ============================================================
# 7. BINARY ANNOTATION TRANSITIONS
# ============================================================

log("\n7. BINARY ANNOTATION TRANSITIONS")
log("-" * 80)

RATER_COLUMNS = {
    "isConforming": (
        "isConforming",
        "Rater2isConforming"
    ),

    "isAtomic": (
        "Rater1isAtomic",
        "Rater2isAtomic"
    ),

    "isAmbiguous": (
        "Rater1isAmbiguous",
        "Rater2isAmbiguous"
    ),

    "hasQualityProperty": (
        "Rater1hasQualityProperties",
        "Rater2hasQualityProperties"
    )
}

candidate_ids = set(candidate["requirementID"])

scopes = {
    "all_quality_assessed": (
        released["quality_assessed"]
    ),

    "nonpilot_product_quality": (
        pd.Series(
            released.index.isin(candidate_ids),
            index=released.index
        )
    ),

    "unchanged_quality_assessed": (
        released["quality_assessed"]
        & ~text_changed
    )
}

transition_results = []
revision_records = []
version_summary = []

for variable, (rater1_col, rater2_col) in (
    RATER_COLUMNS.items()
):

    a = original[rater1_col]
    b = original[rater2_col]
    final = released[variable]

    valid = (
        a.isin(["0", "1"])
        & b.isin(["0", "1"])
        & final.isin(["0", "1"])
    )

    log(f"\nVariable: {variable}")

    for scope, scope_mask in scopes.items():

        mask = valid & scope_mask

        a_sub = a.loc[mask]
        b_sub = b.loc[mask]
        final_sub = final.loc[mask]

        consensus = a_sub.eq(b_sub)

        changed = (
            consensus
            & final_sub.ne(a_sub)
        )

        result = {
            "variable": variable,
            "scope": scope,
            "records": int(mask.sum()),
            "original_consensus": int(consensus.sum()),
            "consensus_revised": int(changed.sum()),
            "consensus_revision_pct": (
                100 * changed.sum() / consensus.sum()
                if consensus.sum() else np.nan
            ),
            "revision_0_to_1": int(
                (
                    changed
                    & a_sub.eq("0")
                    & final_sub.eq("1")
                ).sum()
            ),
            "revision_1_to_0": int(
                (
                    changed
                    & a_sub.eq("1")
                    & final_sub.eq("0")
                ).sum()
            ),
            "original_interrater_kappa": safe_kappa(
                a_sub, b_sub
            ),
            "rater1_released_kappa": safe_kappa(
                a_sub, final_sub
            ),
            "rater2_released_kappa": safe_kappa(
                b_sub, final_sub
            )
        }

        version_summary.append(result)

        for x in ["0", "1"]:

            for y in ["0", "1"]:

                for z in ["0", "1"]:

                    count = int(
                        (
                            a_sub.eq(x)
                            & b_sub.eq(y)
                            & final_sub.eq(z)
                        ).sum()
                    )

                    transition_results.append({
                        "variable": variable,
                        "scope": scope,
                        "rater1": x,
                        "rater2": y,
                        "released": z,
                        "records": count
                    })

        log(
            f"  {scope:30s} | "
            f"Revisions={result['consensus_revised']:4d} | "
            f"0->1={result['revision_0_to_1']:4d} | "
            f"1->0={result['revision_1_to_0']:4d} | "
            f"Rate={result['consensus_revision_pct']:.2f}%"
        )

    revised = valid & a.eq(b) & final.ne(a)

    for requirement_id in released.index[revised]:

        revision_records.append({
            "requirementID": requirement_id,
            "projectID": released.at[
                requirement_id, "projectID"
            ],
            "variable": variable,
            "original_consensus": a.at[requirement_id],
            "released_value": final.at[requirement_id],
            "text_changed": bool(
                text_changed.at[requirement_id]
            ),
            "original_text": original.at[
                requirement_id, "RequirementText"
            ],
            "released_text": released.at[
                requirement_id, "requirementText"
            ]
        })

version_df = pd.DataFrame(version_summary)

register_issue(
    "V03",
    "Substantial singularity consensus revisions.",
    "UNRESOLVED_RATIONALE",
    "Keep released labels; evaluate original-consensus "
    "preserved and unchanged-text sensitivity populations."
)

# ============================================================
# 8. AMBIGUITY REFERENCE-VERSION INVESTIGATION
# ============================================================

log("\n8. AMBIGUITY REFERENCE-VERSION INVESTIGATION")
log("-" * 80)

ambiguity = read_csv(AMBIGUITY_AUDIT)

assert len(ambiguity) == 350
assert ambiguity["requirementID"].is_unique

audit_current = released.loc[
    ambiguity["requirementID"],
    "isAmbiguous"
].to_numpy()

assert np.array_equal(
    audit_current,
    ambiguity["current_zenodo_reference"].to_numpy()
)

reference_columns = [
    "benchmark_reference",
    "expert_artifact_reference",
    "sample_key_reference",
    "current_zenodo_reference"
]

ambiguity_results = []

for column in reference_columns:

    reference = ambiguity[column]
    expert = ambiguity["expert"]

    mismatch = reference.ne(
        ambiguity["current_zenodo_reference"]
    )

    ambiguity_results.append({
        "reference": column,
        "records": len(ambiguity),
        "positive_labels": int(reference.eq("1").sum()),
        "differences_from_current": int(mismatch.sum()),
        "expert_agreement": float(
            reference.eq(expert).mean()
        ),
        "expert_kappa": safe_kappa(
            reference, expert
        )
    })

ambiguity_df = pd.DataFrame(ambiguity_results)

log(ambiguity_df.round(6).to_string(index=False))

ambiguity_conflicts = ambiguity.loc[
    ambiguity[reference_columns].nunique(axis=1).gt(1)
].copy()

log(
    "\nReference-version disagreements: "
    f"{len(ambiguity_conflicts)}"
)

register_issue(
    "V04",
    "Ambiguity reference labels differ between artifacts.",
    "DOCUMENTED_UNRESOLVED_RATIONALE",
    "Use current released labels and report their own "
    "expert agreement separately."
)

# ============================================================
# 9. ANNOTATION REVISION RATIONALE SEARCH
# ============================================================

log("\n9. ANNOTATION REVISION RATIONALE SEARCH")
log("-" * 80)

# Search documentation only.
# Retrieved passages are evidence for manual review,
# not automatically accepted explanations.

evidence_patterns = {
    "singularity_revision": (
        r"(?:atomic|singular).{0,150}"
        r"(?:revis|adjudicat|correct|chang|reannotat)"
        r"|(?:revis|adjudicat|correct|chang|reannotat)"
        r".{0,150}(?:atomic|singular)"
    ),

    "ambiguity_revision": (
        r"ambigu.{0,150}"
        r"(?:revis|adjudicat|correct|chang|reannotat)"
        r"|(?:revis|adjudicat|correct|chang|reannotat)"
        r".{0,150}ambigu"
    ),

    "text_version": (
        r"text.version|original.text|revised.text"
        r"|modified.text|normalized.text"
    )
}

rationale_evidence = []

for archive_path in [ARCHIVE, REPLICATION]:

    with zipfile.ZipFile(archive_path) as archive:

        seen = set()

        for member in archive.infolist():

            if member.is_dir():
                continue

            name = member.filename

            if (
                "__MACOSX" in name
                or Path(name).name.startswith("._")
            ):
                continue

            if Path(name).suffix.lower() not in {
                ".md", ".txt", ".tex"
            }:
                continue

            data = archive.read(member)

            key = (name, sha256(data))

            if key in seen:
                continue

            seen.add(key)

            content = data.decode(
                "utf-8-sig",
                errors="replace"
            )

            for topic, pattern in evidence_patterns.items():

                for match in re.finditer(
                    pattern,
                    content,
                    flags=re.IGNORECASE | re.DOTALL
                ):

                    start = max(0, match.start() - 200)

                    stop = min(
                        len(content),
                        match.end() + 200
                    )

                    excerpt = normalize_text(
                        content[start:stop]
                    )

                    rationale_evidence.append({
                        "topic": topic,
                        "archive": archive_path.name,
                        "member_path": name,
                        "character_offset": match.start(),
                        "evidence_excerpt": excerpt,
                        "status": "MANUAL_REVIEW_REQUIRED"
                    })

rationale_df = pd.DataFrame(
    rationale_evidence,
    columns=[
        "topic",
        "archive",
        "member_path",
        "character_offset",
        "evidence_excerpt",
        "status"
    ]
)

log(f"Candidate evidence passages: {len(rationale_df)}")

if not rationale_df.empty:

    log(
        rationale_df.groupby("topic")
        .size()
        .to_string()
    )

    for topic in evidence_patterns:

        subset = rationale_df.loc[
            rationale_df["topic"].eq(topic)
        ].head(5)

        log(f"\nTopic: {topic}")

        for _, row in subset.iterrows():

            log(
                f"Source: {row['member_path']}"
            )

            log(row["evidence_excerpt"])

# ============================================================
# 10. ANNOTATION SOURCE POLICY
# ============================================================

log("\n10. ANNOTATION SOURCE POLICY")
log("-" * 80)

source_policy = [
    {
        "component": "Primary text",
        "source": "Validated current released dataset",
        "status": "PROPOSED",
        "restriction": "Preserve original source text."
    },

    {
        "component": "Primary classification labels",
        "source": "Current released dataset",
        "status": "PROPOSED",
        "restriction": "No silent relabeling."
    },

    {
        "component": "Non-conformance",
        "source": "Released isConforming",
        "status": "PRIMARY_CANDIDATE",
        "restriction": "Explicit numerical polarity verification."
    },

    {
        "component": "Non-singularity",
        "source": "Released isAtomic",
        "status": "SECONDARY_CONDITIONAL",
        "restriction": "Annotation-version sensitivity required."
    },

    {
        "component": "Ambiguity cue",
        "source": "Released isAmbiguous",
        "status": "EXPLORATORY",
        "restriction": (
            "Do not interpret cue presence as independently "
            "verified semantic ambiguity."
        )
    },

    {
        "component": "Historical rater labels",
        "source": "Original annotation archive",
        "status": "SENSITIVITY_ONLY",
        "restriction": "Not operational model inputs."
    },

    {
        "component": "Expert ambiguity annotations",
        "source": "350-record audit sample",
        "status": "AUDIT_ONLY",
        "restriction": (
            "Do not substitute alternative reference labels "
            "without a documented protocol."
        )
    }
]

policy_df = pd.DataFrame(source_policy)

log(
    policy_df[
        ["component", "source", "status"]
    ].to_string(index=False)
)

# ============================================================
# 11. SENSITIVITY POPULATION CONSTRUCTION
# ============================================================

log("\n11. SENSITIVITY POPULATION SUPPORT")
log("-" * 80)

provenance = provenance.set_index("requirementID")

aligned = provenance.loc[
    candidate["requirementID"]
].copy()

aligned.index = candidate.index


def flag(column):

    values = aligned[column].str.lower()

    if not values.isin(["true", "false"]).all():

        raise ValueError(
            f"Unexpected Boolean values: {column}"
        )

    return values.eq("true")


sensitivity_results = []

sensitivity_membership = candidate[
    ["requirementID", "projectID"]
].copy()

unchanged = ~flag("text_changed")

for variable, config in SEMANTIC_DEFINITIONS.items():

    preserved = flag(
        f"{variable}_agrees_both"
    )

    revised = flag(
        f"{variable}_consensus_revised"
    )

    scopes = {
        "all_candidate": pd.Series(
            True, index=candidate.index
        ),

        "unchanged_text": unchanged,

        "consensus_preserved": preserved,

        "unchanged_consensus_preserved": (
            unchanged & preserved
        ),

        "consensus_revised": revised
    }

    for scope, mask in scopes.items():

        subset = candidate.loc[mask]

        positive = subset[variable].eq(
            config["defect_value"]
        )

        sensitivity_membership[
            f"{variable}_{scope}"
        ] = mask

        sensitivity_results.append({
            "variable": variable,
            "scope": scope,
            "records": len(subset),
            "projects": subset["projectID"].nunique(),
            "defect_positive": int(positive.sum()),
            "defect_negative": int((~positive).sum()),
            "defect_pct": (
                100 * positive.mean()
                if len(subset) else np.nan
            )
        })

sensitivity_df = pd.DataFrame(
    sensitivity_results
)

log(
    sensitivity_df.round(4).to_string(index=False)
)

# ============================================================
# 12. SAVE OUTPUTS
# ============================================================

tables = {
    "01_annotation_semantic_definitions.csv":
        semantic_df,

    "01_annotation_semantic_evidence.csv":
        semantic_evidence,

    "01_original_coding_example_evidence.csv":
        example_matches,

    "01_codebook_source_checksum_inventory.csv":
        hash_df,

    "01_annotation_transition_counts.csv":
        transition_results,

    "01_annotation_version_summary.csv":
        version_df,

    "01_consensus_revision_records.csv":
        revision_records,

    "01_ambiguity_reference_comparison.csv":
        ambiguity_df,

    "01_ambiguity_reference_conflicts.csv":
        ambiguity_conflicts,

    "01_revision_rationale_evidence.csv":
        rationale_df,

    "01_annotation_source_policy.csv":
        policy_df,

    "01_sensitivity_population_support.csv":
        sensitivity_df,

    "01_sensitivity_population_membership.csv":
        sensitivity_membership,

    "01_annotation_issue_register.csv":
        ISSUES
}

for filename, records in tables.items():

    save_table(filename, records)

# ============================================================
# 13. SEMANTICS AND VERSION DECISION MANIFEST
# ============================================================

decision = {
    "research_name": "DSHC",
    "phase": 3,
    "script": "01",
    "created_at": datetime.now().isoformat(),
    "dataset_sha256": dataset_hash,

    "annotation_definitions": SEMANTIC_DEFINITIONS,

    "codebook_source_checksum": expected_hash,

    "codebook_checksum_matches": int(
        len(hash_matches)
    ),

    "text_version_differences": int(
        text_changed.sum()
    ),

    "ambiguity_reference_conflicts": int(
        len(ambiguity_conflicts)
    ),

    "source_policy": source_policy,

    "unresolved_issues": ISSUES,

    "semantic_evidence_collected": True,

    "all_binary_polarities_approved": False,

    "annotation_version_policy_finalized": False,

    "research_population_finalized": False,

    "labels_modified": 0,
    "records_removed": 0,

    "model_training_performed": False,
    "modeling_approved": False
}

decision_path = (
    VALIDATED_DIR /
    "01_annotation_semantics_version_manifest.json"
)

decision_path.write_text(
    json.dumps(
        decision,
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

SAVED.append(decision_path)

# ============================================================
# 14. FINAL SUMMARY
# ============================================================

log("\n" + "=" * 80)
log("01 | FINAL ANNOTATION SEMANTICS AND VERSION SUMMARY")
log("=" * 80)

log(f"Dataset records: {len(df)}")
log(f"Candidate records: {len(candidate)}")
log(f"Candidate projects: {candidate['projectID'].nunique()}")
log(f"Semantic definitions: {len(semantic_df)}")
log(f"Codebook checksum candidates: {len(hash_df)}")
log(f"Codebook checksum matches: {len(hash_matches)}")
log(f"Text version differences: {text_changed.sum()}")
log(f"Ambiguity reference conflicts: {len(ambiguity_conflicts)}")
log(f"Revision rationale passages: {len(rationale_df)}")
log(f"Registered version issues: {len(ISSUES)}")

log("\nANNOTATION VERSION SUMMARY")

log(
    version_df.loc[
        version_df["scope"].eq(
            "nonpilot_product_quality"
        )
    ].round(4).to_string(index=False)
)

log("\nPROPOSED DEFECT ROLES")

log(
    semantic_df[
        [
            "derived_target",
            "defect_value",
            "defect_records",
            "candidate_role",
            "semantic_status"
        ]
    ].to_string(index=False)
)

log("\nRESEARCH STATUS")

log("Semantic evidence collection: COMPLETED")
log("Manual polarity approval: PENDING")
log("Annotation-version policy: PROPOSED")
log("Research population: PROVISIONAL")
log("Dataset freeze: PENDING")
log("Modeling approval: PENDING")
log("Model training: NO")
log("Records removed: 0")
log("Labels modified: 0")
log("Exploration modified: NO")

report_path = (
    REPORT_DIR /
    "01_annotation_semantics_version_resolution_report.txt"
)

log("\nSAVED OUTPUTS")
log("-" * 80)

for path in SAVED + [report_path]:

    log(str(path.relative_to(ROOT)))

log("\n" + "=" * 80)
log("01 | ANNOTATION SEMANTICS AND VERSION AUDIT COMPLETED")
log("=" * 80)

report_path.write_text(
    "\n".join(REPORT) + "\n",
    encoding="utf-8"
)
