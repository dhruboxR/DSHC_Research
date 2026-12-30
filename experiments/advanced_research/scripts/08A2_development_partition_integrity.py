from pathlib import Path
from datetime import datetime, timezone
from collections import Counter

import hashlib
import json
import sys

import pandas as pd


ROOT = Path.cwd()

ADV = ROOT / "experiments/advanced_research"

T = ADV / "outputs/tables"
V = ADV / "outputs/validated"

BASE = ROOT / "experiments/baselines/scripts"

MANIFEST = (

    V / "08A2_development_partition_integrity_manifest.json"
)

PROFILE = (

    T / "08A2_development_partition_profiles.csv"
)

VALIDATION = (

    T / "08A2_validation_checks.csv"
)

CHECKS = []
SOURCES = {}
PROFILES = []

FOLDS = [1, 2, 3]

KEYS = [

    "requirementID",

    "projectID",

    "leakage_group"
]


def check(name, condition):

    CHECKS.append({

        "check": name,

        "passed": bool(condition)
    })

    if not condition:

        raise RuntimeError(name)


def sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(

            lambda: file.read(1024 * 1024),

            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


def register(path):

    path = path.resolve()

    check(

        f"Source exists: {path.name}",

        path.is_file()
    )

    SOURCES[str(path)] = sha256(path)

    return path


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 13 | ADVANCED DSHC RESEARCH")
print("08A2 | DEVELOPMENT PARTITION INTEGRITY")
print("=" * 72)

check(

    "Stage not previously completed",

    not MANIFEST.exists()

    and not PROFILE.exists()

    and not VALIDATION.exists()
)


# ============================================================
# 1. VERIFY APPROVED PROTOCOL
# ============================================================

approval_path = register(

    V / "07D_protocol_approval_manifest.json"
)

check(

    "Approval manifest integrity",

    sha256(approval_path)

    == "126bb3222963d9886fb2b0f925eb5a2b94454009f04eef844e7016735ac44fbb"
)

approval_manifest = json.loads(
    approval_path.read_text()
)

for artifact in approval_manifest[
    "exported_artifacts"
]:

    path = register(

        ROOT / artifact["path"]
    )

    check(

        "Approved protocol artifact integrity",

        sha256(path) == artifact["sha256"]
    )

check(

    "Traditional training authorization",

    set(

        approval_manifest[
            "development_training_models"
        ]

    ) == {"A01", "A02"}
)

print("Approved experimental scope: VERIFIED")


# ============================================================
# 2. VERIFY AND INITIALIZE ORIGINAL LOADER
# ============================================================

loader_path = (

    BASE / "dshc_dataset_loader.py"
).resolve()

expected = {

    digest

    for filename, digest in approval_manifest[
        "source_artifacts"
    ].items()

    if Path(filename).resolve() == loader_path
}

check(

    "Unique loader checksum registered",

    len(expected) == 1
)

check(

    "Original loader source integrity",

    sha256(loader_path) == next(iter(expected))
)

register(loader_path)

sys.dont_write_bytecode = True

sys.path.insert(
    0,
    str(BASE)
)

from dshc_dataset_loader import (

    FrozenDatasetLoader,

    STAGES,

    POPULATION_FILES,

    PREP
)

loader = FrozenDatasetLoader()

register(loader._release_path)

register(loader._authorization_path)

print("Original loader initialization: PASS")


# ============================================================
# 3. VERIFY ORIGINAL CLASSIFICATION TAXONOMY
# ============================================================

parent_columns = loader.taxonomy[
    "parent_target_columns"
]

child_columns = loader.taxonomy[
    "child_target_columns"
]

TARGETS = parent_columns + child_columns

check(

    "Original parent target count",

    len(parent_columns) == 9
)

check(

    "Original child target count",

    len(child_columns) == 40
)

check(

    "Unique classification target names",

    len(set(TARGETS)) == 49
)

taxonomy_path = loader._verified_path(

    f"{PREP}/validated/03_hierarchical_taxonomy.json"
)

register(taxonomy_path)

print("Original 49-target taxonomy: VERIFIED")


# ============================================================
# 4. LOAD PRIMARY POPULATION METADATA ONLY
# ============================================================

primary_path = loader._verified_path(

    f"{PREP}/validated/{POPULATION_FILES['primary']}"
)

register(primary_path)

primary_metadata = pd.read_csv(

    primary_path,

    usecols=[

        "requirementID",

        "projectID"
    ],

    dtype=str,

    encoding="utf-8",

    keep_default_na=False,

    na_filter=False
)

check(

    "Frozen primary population reproduced",

    len(primary_metadata) == 1726
)

check(

    "Primary requirement IDs unique",

    primary_metadata["requirementID"].is_unique
)

check(

    "Primary metadata complete",

    primary_metadata.ne("").all().all()
)

primary_ids = set(

    primary_metadata["requirementID"]
)

primary_projects = primary_metadata.set_index(

    "requirementID"

)["projectID"]

print("Primary population metadata: VERIFIED")


# ============================================================
# 5. RECOVER FROZEN PARTITION ASSIGNMENTS
# ============================================================

assignments = {}

for stage in [

    "outer",

    "crossfit",

    "nested_tuning",

    "final_refit_tuning"
]:

    filename = STAGES[stage]["file"]

    path = loader._verified_path(

        f"{PREP}/splits/{filename}"
    )

    register(path)

    frame = loader._read_csv(

        "splits",

        filename
    )

    check(

        f"{stage}: required metadata available",

        set(KEYS) <= set(frame.columns)
    )

    frame = frame.loc[

        frame["requirementID"].isin(
            primary_ids
        )

    ].copy()

    check(

        f"{stage}: nonempty primary assignments",

        not frame.empty
    )

    check(

        f"{stage}: metadata fields complete",

        frame[KEYS].ne("").all().all()
    )

    check(

        f"{stage}: primary project alignment",

        frame["requirementID"].map(

            primary_projects

        ).eq(

            frame["projectID"]

        ).all()
    )

    assignments[stage] = frame

    print(

        f"Frozen {stage} assignments: VERIFIED"
    )


# ============================================================
# 6. METADATA VALIDATION UTILITIES
# ============================================================

def ids(frame):

    return set(frame["requirementID"])


def select(frame, **conditions):

    result = frame

    for column, value in conditions.items():

        result = result.loc[

            result[column].eq(str(value))
        ]

    return result.copy()


def validate_alignment(frame, reference, label):

    check(

        f"{label}: identifiers unique",

        frame["requirementID"].is_unique
    )

    check(

        f"{label}: reference membership",

        ids(frame) <= ids(reference)
    )

    expected = reference.set_index(

        "requirementID"

    )[["projectID", "leakage_group"]]

    aligned = expected.loc[

        frame["requirementID"].tolist()
    ]

    for column in [

        "projectID",

        "leakage_group"
    ]:

        check(

            f"{label}: {column} alignment",

            aligned[column].tolist()

            == frame[column].tolist()
        )


def validate_pair(

    fit,

    validation,

    population,

    stage,

    outer_fold,

    crossfit_fold=None,

    tuning_fold=None
):

    label = (

        f"{stage}/outer={outer_fold}/"

        f"crossfit={crossfit_fold}/"

        f"tuning={tuning_fold}"
    )

    check(

        f"{label}: both partitions nonempty",

        len(fit) > 0

        and len(validation) > 0
    )

    validate_alignment(

        fit,

        population,

        label + "/fit"
    )

    validate_alignment(

        validation,

        population,

        label + "/validation"
    )

    check(

        f"{label}: requirement isolation",

        ids(fit).isdisjoint(

            ids(validation)
        )
    )

    check(

        f"{label}: project isolation",

        set(fit["projectID"]).isdisjoint(

            validation["projectID"]
        )
    )

    check(

        f"{label}: leakage component isolation",

        set(fit["leakage_group"]).isdisjoint(

            validation["leakage_group"]
        )
    )

    check(

        f"{label}: complete population coverage",

        ids(fit) | ids(validation)

        == ids(population)
    )

    PROFILES.append({

        "stage": stage,

        "outer_fold": outer_fold,

        "crossfit_fold": crossfit_fold,

        "tuning_fold": tuning_fold,

        "fit_records": len(fit),

        "validation_records": len(validation),

        "fit_projects": fit["projectID"].nunique(),

        "validation_projects":
            validation["projectID"].nunique(),

        "fit_components":
            fit["leakage_group"].nunique(),

        "validation_components":
            validation["leakage_group"].nunique(),

        "requirement_overlap": 0,

        "project_overlap": 0,

        "leakage_component_overlap": 0
    })


def verify_complete_validation_coverage(

    validation_frames,

    population,

    label
):

    counts = Counter(

        requirement

        for frame in validation_frames

        for requirement in frame["requirementID"]
    )

    check(

        f"{label}: every record validated",

        set(counts) == ids(population)
    )

    check(

        f"{label}: exactly one validation appearance",

        all(

            count == 1

            for count in counts.values()
        )
    )


# ============================================================
# 7. VALIDATE OUTER DEVELOPMENT PARTITIONS
# ============================================================

outer = assignments["outer"]

development = {}

expected_development = {

    1: 860,

    2: 934,

    3: 779
}

for fold in FOLDS:

    population = select(

        outer,

        fold=fold
    )

    check(

        f"Outer {fold}: complete primary population",

        ids(population) == primary_ids

        and population["requirementID"].is_unique
    )

    train = select(

        population,

        partition="train"
    )

    # Nondevelopment metadata is inspected solely to
    # verify that no project or leakage group crosses
    # the authorized development boundary.

    nondevelopment = population.loc[

        population["partition"].ne("train")

    ].copy()

    validate_pair(

        train,

        nondevelopment,

        population,

        stage="outer_metadata_boundary",

        outer_fold=fold
    )

    check(

        f"Outer {fold}: historical development count",

        len(train) == expected_development[fold]
    )

    development[fold] = train

    print(

        f"\nOuter fold {fold} | "

        f"Development records={len(train)} | "

        f"Projects={train['projectID'].nunique()} | "

        f"Components={train['leakage_group'].nunique()} | "

        "PASS"
    )


# ============================================================
# 8. VALIDATE CROSSFITTING AND NESTED TUNING
# ============================================================

crossfit = assignments["crossfit"]

nested = assignments["nested_tuning"]

for fold in FOLDS:

    outer_development = development[fold]

    crossfit_holdouts = []

    for crossfit_fold in FOLDS:

        context = {

            "outer_fold": fold,

            "crossfit_fold": crossfit_fold
        }

        fit = select(

            crossfit,

            **context,

            role="crossfit_fit"
        )

        holdout = select(

            crossfit,

            **context,

            role="crossfit_holdout"
        )

        validate_pair(

            fit,

            holdout,

            outer_development,

            stage="crossfit",

            outer_fold=fold,

            crossfit_fold=crossfit_fold
        )

        crossfit_holdouts.append(holdout)

        tuning_validations = []

        for tuning_fold in FOLDS:

            tuning_context = {

                **context,

                "tuning_fold": tuning_fold
            }

            tuning_fit = select(

                nested,

                **tuning_context,

                role="tuning_fit"
            )

            tuning_validation = select(

                nested,

                **tuning_context,

                role="tuning_validation"
            )

            validate_pair(

                tuning_fit,

                tuning_validation,

                fit,

                stage="nested_tuning",

                outer_fold=fold,

                crossfit_fold=crossfit_fold,

                tuning_fold=tuning_fold
            )

            tuning_validations.append(

                tuning_validation
            )

        verify_complete_validation_coverage(

            tuning_validations,

            fit,

            f"Nested outer {fold}/crossfit {crossfit_fold}"
        )

        print(

            f"Outer {fold} | "

            f"Crossfit {crossfit_fold} | "

            f"Fit={len(fit)} | "

            f"Holdout={len(holdout)} | "

            "Nested tuning=PASS"
        )

    verify_complete_validation_coverage(

        crossfit_holdouts,

        outer_development,

        f"Outer {fold} crossfitting"
    )


# ============================================================
# 9. VALIDATE FINAL-REFIT TUNING PARTITIONS
# ============================================================

refit = assignments[
    "final_refit_tuning"
]

for fold in FOLDS:

    refit_validations = []

    for tuning_fold in FOLDS:

        context = {

            "outer_fold": fold,

            "tuning_fold": tuning_fold
        }

        fit = select(

            refit,

            **context,

            role="refit_tuning_fit"
        )

        validation = select(

            refit,

            **context,

            role="refit_tuning_validation"
        )

        validate_pair(

            fit,

            validation,

            development[fold],

            stage="final_refit_tuning",

            outer_fold=fold,

            tuning_fold=tuning_fold
        )

        refit_validations.append(

            validation
        )

    verify_complete_validation_coverage(

        refit_validations,

        development[fold],

        f"Outer {fold} final-refit tuning"
    )

    print(

        f"Outer {fold} | "

        "Final-refit tuning=PASS"
    )


# ============================================================
# 10. FINAL STRUCTURAL VALIDATION
# ============================================================

profile = pd.DataFrame(PROFILES)

development_slots = sum(

    len(frame)

    for frame in development.values()
)

check(

    "Historical development slots reproduced",

    development_slots == 2573
)

expected_profiles = {

    "outer_metadata_boundary": 3,

    "crossfit": 9,

    "nested_tuning": 27,

    "final_refit_tuning": 9
}

actual_profiles = (

    profile.groupby("stage")

    .size()

    .to_dict()
)

check(

    "Complete original validation structure",

    actual_profiles == expected_profiles
)

check(

    "No requirement boundary violations",

    profile["requirement_overlap"].eq(0).all()
)

check(

    "No project boundary violations",

    profile["project_overlap"].eq(0).all()
)

check(

    "No leakage group violations",

    profile["leakage_component_overlap"].eq(0).all()
)

check(

    "All validation checks passed",

    all(item["passed"] for item in CHECKS)
)


# ============================================================
# 11. EXPORT VERIFIED PARTITION PROFILES
# ============================================================

profile.to_csv(

    PROFILE,

    index=False
)

pd.DataFrame(CHECKS).to_csv(

    VALIDATION,

    index=False
)

manifest = {

    "research_name": "DSHC",

    "phase": 13,

    "script": "08A2_development_partition_integrity",

    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),

    "primary_population": 1726,

    "parent_targets": 9,

    "child_targets": 40,

    "development_slots": development_slots,

    "outer_folds": 3,

    "crossfit_partition_pairs": 9,

    "nested_tuning_partition_pairs": 27,

    "final_refit_tuning_pairs": 9,

    "partition_profiles": len(profile),

    "requirement_boundary_violations": 0,

    "project_boundary_violations": 0,

    "leakage_component_violations": 0,

    "metadata_only_audit": True,

    "nondevelopment_split_metadata_inspected": True,

    "requirement_text_loaded_for_analysis": False,

    "classification_target_values_loaded": False,

    "heldout_outcomes_loaded": False,

    "model_training_performed": False,

    "frozen_artifacts_modified": False,

    "validation_checks": len(CHECKS),

    "failed_validation_checks": 0,

    "source_artifacts": SOURCES,

    "exported_artifacts": [

        {

            "path": str(path.relative_to(ROOT)),

            "sha256": sha256(path)
        }

        for path in [PROFILE, VALIDATION]
    ]
}

MANIFEST.write_text(

    json.dumps(

        manifest,

        indent=2
    ) + "\n"
)


# ============================================================
# 12. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 72)
print("08A2 | FINAL DEVELOPMENT PARTITION SUMMARY")
print("=" * 72)

print("Primary requirements           : 1726")

print("Parent targets                 : 9")

print("Child targets                  : 40")

print("Development slots              :", development_slots)

print("Outer partition boundaries     : 3")

print("Crossfit partition pairs       : 9")

print("Nested tuning partition pairs  : 27")

print("Final-refit tuning pairs       : 9")

print("Partition profiles             :", len(profile))

print("Requirement boundary violations: 0")

print("Project boundary violations    : 0")

print("Leakage component violations   : 0")

print("Validation checks              :", len(CHECKS))

print("Failed validation checks       : 0")

print("\nRESEARCH STATUS")

print("Original frozen partitions   : VERIFIED")

print("Development boundaries       : VERIFIED")

print("Project-level isolation      : PASS")

print("Leakage component isolation  : PASS")

print("Classification targets loaded: NO")

print("Held-out outcomes loaded     : NO")

print("Model training               : NO")

print("Frozen artifacts modified    : NO")

print("\nManifest checksum:")

print(sha256(MANIFEST))

print("=" * 72)
print("08A2 | DEVELOPMENT PARTITION INTEGRITY COMPLETED")
print("=" * 72)
