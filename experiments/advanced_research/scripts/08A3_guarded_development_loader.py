from pathlib import Path
from datetime import datetime, timezone

import ast
import csv
import hashlib
import json
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parents[3]

ADV = ROOT / "experiments/advanced_research"

T = ADV / "outputs/tables"
V = ADV / "outputs/validated"

BASE = ROOT / "experiments/baselines/scripts"

PREVIOUS = (

    V / "08A2_development_partition_integrity_manifest.json"
)

MANIFEST = (

    V / "08A3_guarded_development_loader_manifest.json"
)

PROFILE = (

    T / "08A3_guarded_loader_profiles.csv"
)

EXPECTED_PREVIOUS = (
    "63b39bb77c2ef3fb9e92e2743e241612285af02bb594febb830a9260f1522e01"
)

KEYS = [

    "requirementID",

    "projectID",

    "leakage_group"
]

AUTHORIZED_ROLES = {

    "outer": {

        "train"
    },

    "crossfit": {

        "crossfit_fit",

        "crossfit_holdout"
    },

    "nested_tuning": {

        "tuning_fit",

        "tuning_validation"
    },

    "final_refit_tuning": {

        "refit_tuning_fit",

        "refit_tuning_validation"
    }
}


def sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(

            lambda: file.read(1024 * 1024),

            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


def require(name, condition):

    if not condition:

        raise RuntimeError(name)


# ============================================================
# 1. GUARDED DEVELOPMENT LOADER
# ============================================================

class GuardedDevelopmentLoader:

    def __init__(self, outer_fold):

        if outer_fold not in [1, 2, 3]:

            raise ValueError("Invalid outer fold")

        self.outer_fold = outer_fold

        self.sources = {}

        require(

            "Development partition audit integrity",

            sha256(PREVIOUS) == EXPECTED_PREVIOUS
        )

        previous = json.loads(
            PREVIOUS.read_text()
        )

        self.sources[str(PREVIOUS)] = (
            EXPECTED_PREVIOUS
        )

        require(

            "Previous partition audit passed",

            previous["failed_validation_checks"] == 0
        )

        for artifact in previous[
            "exported_artifacts"
        ]:

            path = ROOT / artifact["path"]

            require(

                f"Previous artifact verified: {path.name}",

                sha256(path) == artifact["sha256"]
            )

        approval_path = (

            ADV / "configs/"
            "07D_approved_experimental_protocol.json"
        )

        require(

            "Approved protocol checksum",

            sha256(approval_path)

            == "d4c37d4e2288d3949e74c803d7a12b8ffef85a2ca5fd267b66303ace48c9e01a"
        )

        self.sources[str(approval_path)] = (
            sha256(approval_path)
        )

        approval = json.loads(
            approval_path.read_text()
        )

        for model_id in ["A01", "A02"]:

            require(

                f"{model_id} development authorization",

                approval["model_authorizations"][
                    model_id
                ]["development_training"]
            )

        require(

            "Held-out access prohibited",

            not approval["global_restrictions"][
                "heldout_outcome_access_authorized"
            ]
        )

        loader_path = (

            BASE / "dshc_dataset_loader.py"
        ).resolve()

        expected_loader = {

            digest

            for name, digest in previous[
                "source_artifacts"
            ].items()

            if Path(name).resolve() == loader_path
        }

        require(

            "Unique registered loader checksum",

            len(expected_loader) == 1
        )

        require(

            "Original loader source integrity",

            sha256(loader_path)

            == next(iter(expected_loader))
        )

        self.sources[str(loader_path)] = (
            sha256(loader_path)
        )

        sys.dont_write_bytecode = True

        if str(BASE) not in sys.path:

            sys.path.insert(
                0,
                str(BASE)
            )

        from dshc_dataset_loader import (

            FrozenDatasetLoader,

            DatasetBatch,

            STAGES,

            POPULATION_FILES,

            PREP
        )

        self.original = FrozenDatasetLoader()

        self.Batch = DatasetBatch

        self.stages = STAGES

        self.prep = PREP

        self.population_file = (
            POPULATION_FILES["primary"]
        )

        self.taxonomy = self.original.taxonomy

        self.parent_columns = self.taxonomy[
            "parent_target_columns"
        ]

        self.child_columns = self.taxonomy[
            "child_target_columns"
        ]

        self.target_columns = (

            self.parent_columns

            + self.child_columns
        )

        require(

            "Original classification dimensions",

            len(self.parent_columns) == 9

            and len(self.child_columns) == 40
        )

        # Read only primary population identity metadata.
        # Do not materialize requirement text or labels here.

        path = self.verified_file(

            "validated",

            self.population_file
        )

        primary = pd.read_csv(

            path,

            usecols=[

                "requirementID",

                "projectID"
            ],

            dtype=str,

            encoding="utf-8",

            keep_default_na=False,

            na_filter=False
        )

        require(

            "Original primary population",

            len(primary) == 1726

            and primary["requirementID"].is_unique
        )

        self.primary_ids = set(

            primary["requirementID"]
        )

        self.development = (

            self.original._outer.loc[

                self.original._outer["fold"].eq(
                    str(outer_fold)
                )

                & self.original._outer["partition"].eq(
                    "train"
                )

                & self.original._outer["requirementID"].isin(

                    self.primary_ids
                ),

                KEYS

            ].copy()
        )

        expected_sizes = {

            1: 860,

            2: 934,

            3: 779
        }

        require(

            "Original development population count",

            len(self.development)

            == expected_sizes[outer_fold]
        )

        require(

            "Development identifiers unique",

            self.development[
                "requirementID"
            ].is_unique
        )

        self.allowed_ids = set(

            self.development["requirementID"]
        )


    # ========================================================
    # 2. CHECKSUM-VERIFIED FROZEN ARTIFACT ACCESS
    # ========================================================

    def verified_file(self, directory, filename):

        path = self.original._verified_path(

            f"{self.prep}/{directory}/{filename}"
        )

        self.sources[str(path.resolve())] = (

            sha256(path)
        )

        return path


    # ========================================================
    # 3. STREAM AND RETAIN AUTHORIZED ROWS ONLY
    # ========================================================

    def selected_rows(

        self,

        directory,

        filename,

        requested_ids,

        columns
    ):

        requested = set(requested_ids)

        if not requested <= self.allowed_ids:

            raise PermissionError(

                "Requested records cross development boundary"
            )

        require(

            "Requested identifiers unique",

            len(requested_ids) == len(requested)
        )

        path = self.verified_file(

            directory,

            filename
        )

        retained = {}

        with path.open(

            "r",

            encoding="utf-8",

            newline=""

        ) as file:

            reader = csv.reader(file)

            header = next(reader)

            require(

                f"{filename}: requested columns available",

                set(columns) <= set(header)

                and "requirementID" in header
            )

            id_index = header.index(
                "requirementID"
            )

            positions = [

                header.index(column)

                for column in columns
            ]

            for row in reader:

                require(

                    f"{filename}: valid CSV row",

                    len(row) == len(header)
                )

                requirement_id = row[id_index]

                # Excluded records are discarded before
                # target extraction or numerical conversion.

                if requirement_id not in requested:

                    continue

                require(

                    f"{filename}: selected ID unique",

                    requirement_id not in retained
                )

                retained[requirement_id] = [

                    row[position]

                    for position in positions
                ]

        require(

            f"{filename}: complete selected population",

            set(retained) == requested
        )

        return pd.DataFrame(

            [

                retained[requirement_id]

                for requirement_id in requested_ids
            ],

            columns=columns
        )


    # ========================================================
    # 4. AUTHORIZED PARTITION METADATA
    # ========================================================

    def partition(

        self,

        stage,

        role,

        crossfit_fold=None,

        tuning_fold=None
    ):

        if (

            stage not in AUTHORIZED_ROLES

            or role not in AUTHORIZED_ROLES[stage]

        ):

            raise PermissionError(

                f"Unauthorized partition: {stage}/{role}"
            )

        requires_crossfit = stage in {

            "crossfit",

            "nested_tuning"
        }

        requires_tuning = stage in {

            "nested_tuning",

            "final_refit_tuning"
        }

        if requires_crossfit:

            if crossfit_fold not in [1, 2, 3]:

                raise ValueError(

                    "Valid crossfit fold required"
                )

        elif crossfit_fold is not None:

            raise ValueError(

                "Unexpected crossfit fold"
            )

        if requires_tuning:

            if tuning_fold not in [1, 2, 3]:

                raise ValueError(

                    "Valid tuning fold required"
                )

        elif tuning_fold is not None:

            raise ValueError(

                "Unexpected tuning fold"
            )

        if stage == "outer":

            selected = self.development.copy()

        else:

            filename = self.stages[stage]["file"]

            self.verified_file(

                "splits",

                filename
            )

            assignments = self.original._read_csv(

                "splits",

                filename
            )

            mask = (

                assignments["outer_fold"].eq(

                    str(self.outer_fold)
                )

                & assignments["role"].eq(role)

                & assignments["requirementID"].isin(

                    self.primary_ids
                )
            )

            if requires_crossfit:

                mask &= assignments[

                    "crossfit_fold"

                ].eq(

                    str(crossfit_fold)
                )

            if requires_tuning:

                mask &= assignments[

                    "tuning_fold"

                ].eq(

                    str(tuning_fold)
                )

            selected = assignments.loc[

                mask,

                KEYS

            ].copy()

        require(

            "Requested partition nonempty",

            not selected.empty
        )

        require(

            "Requested identifiers unique",

            selected["requirementID"].is_unique
        )

        selected_ids = set(

            selected["requirementID"]
        )

        if not selected_ids <= self.allowed_ids:

            raise PermissionError(

                "Partition crosses outer development boundary"
            )

        if stage == "nested_tuning":

            parent_fit = self.partition(

                stage="crossfit",

                role="crossfit_fit",

                crossfit_fold=crossfit_fold
            )

            if not selected_ids <= set(

                parent_fit["requirementID"]

            ):

                raise PermissionError(

                    "Nested partition crosses crossfit-fit boundary"
                )

        selected = selected.sort_values(

            "requirementID"

        ).reset_index(drop=True)

        reference = self.development.set_index(

            "requirementID"

        ).loc[

            selected["requirementID"].tolist()
        ]

        for column in [

            "projectID",

            "leakage_group"
        ]:

            require(

                f"Partition {column} alignment",

                selected[column].tolist()

                == reference[column].tolist()
            )

        return selected


    # ========================================================
    # 5. RETURN AUTHORIZED DEVELOPMENT BATCH
    # ========================================================

    def load(

        self,

        stage,

        role,

        crossfit_fold=None,

        tuning_fold=None
    ):

        self.original._assert_authorized()

        metadata = self.partition(

            stage=stage,

            role=role,

            crossfit_fold=crossfit_fold,

            tuning_fold=tuning_fold
        )

        requested_ids = metadata[

            "requirementID"

        ].tolist()

        texts = self.selected_rows(

            "validated",

            self.population_file,

            requested_ids,

            [

                "requirementID",

                "projectID",

                "requirementText"
            ]
        )

        targets = self.selected_rows(

            "validated",

            "03_primary_hierarchical_targets.csv",

            requested_ids,

            [

                "requirementID",

                "projectID",

                *self.target_columns
            ]
        )

        for frame in [texts, targets]:

            require(

                "Requirement order aligned",

                frame["requirementID"].tolist()

                == requested_ids
            )

            require(

                "Project order aligned",

                frame["projectID"].tolist()

                == metadata["projectID"].tolist()
            )

        require(

            "Nonblank requirement text",

            texts["requirementText"].str.strip().ne("").all()
        )

        labels = targets[

            self.target_columns
        ].copy()

        require(

            "All target values binary",

            labels.isin(["0", "1"]).all().all()
        )

        labels = labels.astype(int)

        require(

            "Target dimensions",

            labels.shape == (len(metadata), 49)
        )

        # Linguistic features are deliberately not loaded.
        # A01 and A02 must learn from text only.

        return self.Batch(

            metadata=metadata,

            text=texts["requirementText"].reset_index(

                drop=True
            ),

            targets=labels.reset_index(

                drop=True
            ),

            linguistic_features=pd.DataFrame(

                index=range(len(metadata))
            ),

            population="primary",

            task="classification",

            stage=stage,

            role=role,

            outer_fold=self.outer_fold,

            crossfit_fold=crossfit_fold,

            tuning_fold=tuning_fold
        )


# ============================================================
# 6. DEVELOPMENT LOADER PREFLIGHT
# ============================================================

def main():

    print("=" * 72)
    print("DSHC RESEARCH")
    print("PHASE 13 | ADVANCED DSHC RESEARCH")
    print("08A3 | GUARDED DEVELOPMENT LOADER")
    print("=" * 72)

    require(

        "Stage not previously completed",

        not MANIFEST.exists()

        and not PROFILE.exists()
    )

    profiles = []
    sources = {}

    denied_requests = 0

    outer_sizes = []

    for outer_fold in [1, 2, 3]:

        loader = GuardedDevelopmentLoader(

            outer_fold
        )

        # Verify prohibited requests fail before
        # requested text or target extraction.

        for prohibited_role in [

            "test",

            "calibration"
        ]:

            try:

                loader.load(

                    stage="outer",

                    role=prohibited_role
                )

            except PermissionError:

                denied_requests += 1

            else:

                raise RuntimeError(

                    "Prohibited partition request succeeded"
                )

        contexts = [

            {

                "stage": "outer",

                "role": "train"
            },

            {

                "stage": "crossfit",

                "role": "crossfit_fit",

                "crossfit_fold": 1
            },

            {

                "stage": "crossfit",

                "role": "crossfit_holdout",

                "crossfit_fold": 1
            },

            {

                "stage": "nested_tuning",

                "role": "tuning_fit",

                "crossfit_fold": 1,

                "tuning_fold": 1
            },

            {

                "stage": "nested_tuning",

                "role": "tuning_validation",

                "crossfit_fold": 1,

                "tuning_fold": 1
            },

            {

                "stage": "final_refit_tuning",

                "role": "refit_tuning_fit",

                "tuning_fold": 1
            },

            {

                "stage": "final_refit_tuning",

                "role": "refit_tuning_validation",

                "tuning_fold": 1
            }
        ]

        for context in contexts:

            batch = loader.load(**context)

            if context["stage"] == "outer":

                outer_sizes.append(batch.size)

            expected_fit = context["role"] in {

                "train",

                "crossfit_fit",

                "tuning_fit",

                "refit_tuning_fit"
            }

            require(

                "Original fit authorization preserved",

                batch.fit_allowed == expected_fit
            )

            if expected_fit:

                batch.require_fit()

            else:

                try:

                    batch.require_fit()

                except PermissionError:

                    denied_requests += 1

                else:

                    raise RuntimeError(

                        "Validation batch allowed model fitting"
                    )

            require(

                "No linguistic features exposed",

                batch.linguistic_features.shape[1] == 0
            )

            profiles.append({

                "outer_fold": outer_fold,

                **context,

                "records": batch.size,

                "parent_targets": 9,

                "child_targets": 40,

                "fit_allowed": batch.fit_allowed,

                "metadata_aligned": True,

                "binary_targets_valid": True,

                "linguistic_features_loaded": False
            })

            print(

                f"Outer {outer_fold} | "

                f"{context['stage']} | "

                f"{context['role']} | "

                f"Records={batch.size} | PASS"
            )

            del batch

        for path, digest in loader.sources.items():

            require(

                "Source checksum consistency",

                path not in sources

                or sources[path] == digest
            )

            sources[path] = digest

        del loader

    require(

        "Original development counts reproduced",

        outer_sizes == [860, 934, 779]
    )

    require(

        "All requested preflight contexts verified",

        len(profiles) == 21
    )

    require(

        "All prohibited requests rejected",

        denied_requests == 15
    )


    # ========================================================
    # 7. INSPECT ORIGINAL TARGET HANDLING
    # ========================================================

    utility = (

        BASE / "dshc_training_preprocessing.py"
    )

    require(

        "Previously observed preprocessing utility checksum",

        sha256(utility)

        == "e441a16b75738267e5c8447fc793d86a3fb94e9da602560485000b93c2bdee84"
    )

    sources[str(utility)] = sha256(utility)

    source = utility.read_text()

    tree = ast.parse(source)

    print("\nORIGINAL TARGET HANDLING INTERFACES")

    for node in tree.body:

        if (

            isinstance(node, ast.FunctionDef)

            and node.name in [

                "training_target_profile",

                "restore_full_probabilities",

                "threshold_probabilities"
            ]

        ):

            print("\nFUNCTION:", node.name)

            print(

                ast.get_source_segment(

                    source,

                    node
                )
            )


    # ========================================================
    # 8. SAVE GUARDED LOADER MANIFEST
    # ========================================================

    source_path = Path(__file__).resolve()

    sources[str(source_path)] = (

        sha256(source_path)
    )

    pd.DataFrame(profiles).to_csv(

        PROFILE,

        index=False
    )

    manifest = {

        "research_name": "DSHC",

        "phase": 13,

        "script": "08A3_guarded_development_loader",

        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "outer_folds": 3,

        "primary_population": 1726,

        "development_slots": sum(outer_sizes),

        "verified_batch_contexts": len(profiles),

        "prohibited_operations_rejected": denied_requests,

        "outer_fold_scoped_loader": True,

        "development_target_values_loaded": True,

        "nondevelopment_target_values_retained": False,

        "full_target_table_materialized": False,

        "csv_streaming_row_filter_applied": True,

        "heldout_outcome_analysis_performed": False,

        "linguistic_features_loaded": False,

        "model_training_performed": False,

        "frozen_artifacts_modified": False,

        "source_artifacts": sources,

        "exported_artifacts": [

            {

                "path": str(PROFILE.relative_to(ROOT)),

                "sha256": sha256(PROFILE)
            }
        ]
    }

    MANIFEST.write_text(

        json.dumps(

            manifest,

            indent=2
        ) + "\n"
    )

    print("\n" + "=" * 72)

    print("08A3 | FINAL GUARDED LOADER SUMMARY")

    print("=" * 72)

    print("Outer folds verified          : 3")

    print("Development slots             :", sum(outer_sizes))

    print("Verified batch contexts       :", len(profiles))

    print("Prohibited operations rejected:", denied_requests)

    print("Classification dimensions     : 49")

    print("Dataset metadata alignment    : PASS")

    print("Binary target validation      : PASS")

    print("Development boundaries        : PASS")

    print("\nRESEARCH STATUS")

    print("Guarded development loader   : READY")

    print("Traditional training interface: READY")

    print("Full target table materialized: NO")

    print("Held-out outcome analysis    : NO")

    print("Linguistic features loaded   : NO")

    print("Model training               : NO")

    print("Frozen artifacts modified    : NO")

    print("\nManifest checksum:")

    print(sha256(MANIFEST))

    print("=" * 72)

    print("08A3 | GUARDED DEVELOPMENT LOADER COMPLETED")

    print("=" * 72)


if __name__ == "__main__":

    main()
