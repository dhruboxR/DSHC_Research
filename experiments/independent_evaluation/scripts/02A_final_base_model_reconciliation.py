import hashlib
import json

from pathlib import Path

import pandas as pd


ROOT = Path.cwd()
BASE = ROOT / "experiments/baselines"
WORK = ROOT / "experiments/independent_evaluation"

FROZEN = (
    ROOT / "dataset/preparation/outputs/frozen/DSHC_v1"
)

CONFIG = WORK / "configs"
TABLES = WORK / "outputs/tables"
VALIDATED = WORK / "outputs/validated"

CHECKS = []
SOURCES = {}
SAVED = []

EXPECTED = {
    1: 860,
    2: 934,
    3: 779
}


def check(name, condition):

    condition = bool(condition)

    CHECKS.append({
        "check": name,
        "status": "PASS" if condition else "FAIL"
    })

    if not condition:
        raise RuntimeError(name)


def sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as handle:

        for chunk in iter(
            lambda: handle.read(1048576), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def relative(path):
    return str(path.relative_to(ROOT))


def register_source(path):

    check(
        f"Source exists: {path.name}",
        path.is_file()
    )

    SOURCES[relative(path)] = sha256(path)


def save_json(path, data):

    path.write_text(
        json.dumps(data, indent=2) + "\n"
    )

    SAVED.append(path)


def save_csv(path, data):

    pd.DataFrame(data).to_csv(
        path, index=False
    )

    SAVED.append(path)


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 9 | INDEPENDENT EVALUATION INTEGRATION")
print("02A | FINAL BASE MODEL REGISTRY RECONCILIATION")
print("=" * 72)


# ----------------------------------------------------------
# 1. Verify frozen artifacts
# ----------------------------------------------------------

release_path = (
    FROZEN / "DSHC_v1_release_manifest.json"
)

check(
    "Frozen release manifest",
    sha256(release_path) ==
    "a109f60d8e1aec0cf51440acf0724379"
    "ab0724a81796bf8dbb37790d8d81511b"
)

release = json.loads(release_path.read_text())

check(
    "Frozen artifact count",
    len(release["artifacts"]) == 422
)

frozen_hashes = {}

for artifact in release["artifacts"]:

    path = FROZEN / artifact["path"]

    check(
        f"Frozen checksum: {artifact['path']}",
        path.is_file()
        and sha256(path) == artifact["sha256"]
    )

    frozen_hashes[path] = artifact["sha256"]


# ----------------------------------------------------------
# 2. Recover approved contracts
# ----------------------------------------------------------

approval_path = (
    CONFIG /
    "01B_practical_effect_calibration_contract.json"
)

contract_path = (
    CONFIG /
    "02_final_base_model_contract.json"
)

register_source(approval_path)
register_source(contract_path)

approval = json.loads(approval_path.read_text())

check(
    "Scientific protocol approved",
    approval["researcher_explicit_approval"] is True
)

contract = json.loads(contract_path.read_text())

for key in [
    "additional_training_authorized",
    "independent_prediction_authorized",
    "reserved_calibration_access_authorized",
    "outer_test_access_authorized"
]:

    check(
        f"Protected authorization: {key}",
        approval[key] is False
        and contract[key] is False
    )


# ----------------------------------------------------------
# 3. Recover verified B02 models
# ----------------------------------------------------------

registry = []

for row in contract["registered_models"]:

    if row["model_id"] != "B02":
        continue

    fold = int(row["outer_fold"])

    check(
        f"B02/{fold}: previous verification",
        row["status"] == "VERIFIED_REFIT_ARTIFACT"
    )

    path = ROOT / row["model_path"]

    register_source(path)

    check(
        f"B02/{fold}: model checksum",
        sha256(path) == row["model_sha256"]
    )

    check(
        f"B02/{fold}: training population",
        row["training_records"] == EXPECTED[fold]
    )

    registry.append({
        "model_id": "B02",
        "outer_fold": fold,
        "target": "hierarchical_classification",
        "selected_C": float(row["selected_C"]),
        "training_records": EXPECTED[fold],
        "model_path": relative(path),
        "model_sha256": sha256(path),
        "training_count_verified": True,
        "status": "VERIFIED"
    })

check(
    "Three B02 final models",
    len(registry) == 3
)


# ----------------------------------------------------------
# 4. Recover D02 register and final models
# ----------------------------------------------------------

defect_register_path = (
    BASE / "outputs/tables/"
    "05_defect_model_register.csv"
)

register_source(defect_register_path)

defect = pd.read_csv(defect_register_path)

required_columns = {
    "model_id",
    "target",
    "outer_fold",
    "crossfit_fold",
    "C",
    "path",
    "sha256"
}

check(
    "Original defect register schema",
    required_columns <= set(defect.columns)
)

final = defect.loc[
    defect["model_id"].eq("D02")
    & defect["target"].eq("non_conformance")
    & defect["crossfit_fold"].isna()
].copy()

check(
    "Three D02 non-conformance final refits",
    len(final) == 3
)

check(
    "D02 outer-fold identities",
    set(final["outer_fold"].astype(int))
    == {1, 2, 3}
)


# ----------------------------------------------------------
# 5. Recover final training-count evidence
# ----------------------------------------------------------

fit_evidence = []

count_columns = [
    "training_records",
    "development_records",
    "train_records",
    "records",
    "n_records",
    "n_samples",
    "training_size",
    "fit_records",
    "training_count",
    "n_train",
    "size"
]

for path in sorted(
    (BASE / "outputs/tables").glob("05_*.csv")
):

    if "fit" not in path.name.lower():
        continue

    header = pd.read_csv(path, nrows=0)

    columns = set(header.columns)

    required = {
        "model_id",
        "target",
        "outer_fold",
        "purpose"
    }

    if not required <= columns:
        continue

    register_source(path)

    available_counts = [
        column for column in count_columns
        if column in columns
    ]

    if not available_counts:

        print(
            f"Training count field requires review: "
            f"{path.name}"
        )

        print("Available columns:", list(header.columns))

        continue

    count_column = available_counts[0]

    selected_columns = list(required) + [count_column]

    if "C" in columns:
        selected_columns.append("C")

    df = pd.read_csv(
        path,
        usecols=selected_columns
    )

    subset = df.loc[
        df["model_id"].eq("D02")
        & df["target"].eq("non_conformance")
        & df["purpose"].eq("final_development_refit")
    ]

    for _, row in subset.iterrows():

        fit_evidence.append({
            "outer_fold": int(row["outer_fold"]),
            "training_records": int(row[count_column]),
            "selected_C": (
                float(row["C"])
                if "C" in columns
                and not pd.isna(row["C"])
                else None
            ),
            "source": relative(path),
            "count_column": count_column
        })


# ----------------------------------------------------------
# 6. Reconcile final D02 model provenance
# ----------------------------------------------------------

for _, row in final.sort_values(
    "outer_fold"
).iterrows():

    fold = int(row["outer_fold"])

    path = (ROOT / str(row["path"])).resolve()

    check(
        f"D02/{fold}: baseline model location",
        path.is_relative_to(BASE.resolve())
    )

    register_source(path)

    check(
        f"D02/{fold}: final filename",
        path.name ==
        f"05_D02_non_conformance_outer_{fold:02d}_final.joblib"
    )

    check(
        f"D02/{fold}: original model checksum",
        sha256(path) == str(row["sha256"])
    )

    selected_C = float(row["C"])

    check(
        f"D02/{fold}: selected regularization",
        selected_C in [0.1, 1.0, 10.0]
    )

    evidence = [
        item for item in fit_evidence
        if item["outer_fold"] == fold
    ]

    count_verified = False

    if evidence:

        check(
            f"D02/{fold}: final development training size",
            all(
                item["training_records"] == EXPECTED[fold]
                for item in evidence
            )
        )

        check(
            f"D02/{fold}: fit configuration agreement",
            all(
                item["selected_C"] is None
                or item["selected_C"] == selected_C
                for item in evidence
            )
        )

        count_verified = True

    registry.append({
        "model_id": "D02",
        "outer_fold": fold,
        "target": "non_conformance",
        "selected_C": selected_C,

        "training_records": (
            EXPECTED[fold]
            if count_verified else None
        ),

        "model_path": relative(path),
        "model_sha256": sha256(path),
        "training_count_verified": count_verified,

        "status": (
            "VERIFIED"
            if count_verified
            else "TRAINING_COUNT_RECONCILIATION_REQUIRED"
        )
    })


check(
    "Six final model identities recovered",
    len(registry) == 6
)

check(
    "Unique final model identities",
    len({
        (row["model_id"], row["outer_fold"])
        for row in registry
    }) == 6
)

verified = sum(
    row["status"] == "VERIFIED"
    for row in registry
)


# ----------------------------------------------------------
# 7. Artifact preservation
# ----------------------------------------------------------

for path, expected in frozen_hashes.items():

    check(
        f"Frozen preservation: {path.name}",
        sha256(path) == expected
    )

for path, expected in SOURCES.items():

    check(
        f"Inherited preservation: {path}",
        sha256(ROOT / path) == expected
    )


# ----------------------------------------------------------
# 8. Save reconciled contracts
# ----------------------------------------------------------

reconciled = {
    **contract,

    "registered_models": registry,
    "verified_final_model_artifacts": verified,

    "final_model_identity_recovery": True,

    "final_model_provenance_verified": (
        verified == 6
    ),

    "additional_model_training_performed": False,
    "model_deserialization_performed": False,
    "synthetic_inference_validated": False,

    "additional_training_authorized": False,
    "independent_prediction_authorized": False,
    "reserved_calibration_access_authorized": False,
    "outer_test_access_authorized": False,

    "reconciliation_sources": SOURCES
}

save_json(
    CONFIG /
    "02A_reconciled_final_base_model_contract.json",
    reconciled
)

save_csv(
    TABLES / "02A_final_base_model_register.csv",
    registry
)

save_csv(
    TABLES / "02A_final_training_evidence.csv",
    fit_evidence
)

save_csv(
    TABLES / "02A_validation_checks.csv",
    CHECKS
)

save_json(
    VALIDATED /
    "02A_final_base_model_reconciliation_manifest.json",
    {
        "status": (
            "COMPLETED"
            if verified == 6
            else "PARTIAL_RECONCILIATION"
        ),
        "frozen_artifacts_verified": 422,
        "final_model_identities": 6,
        "fully_verified_models": verified,
        "validation_checks": len(CHECKS),
        "failed_validation_checks": 0,
        "input_artifacts": SOURCES,

        "artifacts": [
            {
                "path": relative(path),
                "sha256": sha256(path)
            }
            for path in SAVED
        ],

        "model_training_performed": False,
        "reserved_data_loaded": False
    }
)


# ----------------------------------------------------------
# 9. Compact final summary
# ----------------------------------------------------------

print("\n" + "=" * 72)
print("02A | FINAL BASE MODEL RECONCILIATION SUMMARY")
print("=" * 72)

print("Frozen artifacts verified    : 422")
print("B02 final model identities   : 3/3")
print("D02 final model identities   : 3/3")
print(f"Fully verified final models  : {verified}/6")
print(f"Training evidence records    : {len(fit_evidence)}")
print(f"Validation checks            : {len(CHECKS)}")
print("Failed validation checks     : 0")

print("\nRECONCILED FINAL MODEL REGISTER")

print(
    pd.DataFrame(registry)[[
        "model_id",
        "outer_fold",
        "selected_C",
        "training_records",
        "status"
    ]].to_string(index=False)
)

print("\nRESEARCH STATUS")
print("Original B02 models          : PRESERVED")
print("Original D02 models          : RECOVERED")

print(
    "Final model provenance       : "
    + (
        "VERIFIED"
        if verified == 6
        else "RECONCILIATION REQUIRED"
    )
)

print("Model deserialization        : PENDING")
print("Synthetic inference          : PENDING")
print("Additional model training    : NO")
print("Independent prediction       : BLOCKED")
print("Reserved calibration access  : BLOCKED")
print("Outer test access            : BLOCKED")
print("Frozen artifacts modified    : NO")

print("\n" + "=" * 72)
print("02A | FINAL BASE MODEL RECONCILIATION COMPLETED")
print("=" * 72)
