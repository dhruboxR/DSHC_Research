from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json

ROOT = Path.cwd()

WORK = ROOT / "experiments/research_extension"

V = WORK / "outputs/validated"

OUTPUT = V / "06CA_artifact_reconciliation.json"

OLD_05B = (
    "999acf31a634db1c40aa06037bbab6b563"
    "47c9144513d675db6c23dd952f43b4"
)

NEW_05B = (
    "587ce875e41763e177663b45b0e239bca3"
    "f3c71568b2430e46eab962e51f74fd"
)

MANIFEST_05B = V / "05B_final_classifier_refit_manifest.json"

ANCHORS = {

    "05B_classifier_prediction_lock.json":
        "bb19fdb9d578b15f7baf0ea2959264f312"
        "f9bb774763958c5148eebd98e08188",

    "05C_coverage_aware_evaluation_manifest.json":
        "977191e3345a5916dad2ebb7ac35c2c370"
        "49a655c277174f241514370c1fef2d",

    "06A_contextual_encoder_preflight_manifest.json":
        "5cd9814a25d9e3aebb5fc441cef3e57ca"
        "1e6be80a6c38f3a460adb9861a728fe",

    "06B_development_contextual_embedding_manifest.json":
        "f31ae5070afc8b37e488fc73585add0fb"
        "4e838d44941031459c744b0d3437a76",

    "06B_development_embedding_lock.json":
        "fdf384331380bccea3d784fc2baacb45"
        "c85470fb04032c10ddd742a7bced35ff"
}

CHECKS = []
VERIFIED = {}
RECONCILED = []


def check(name, condition):

    CHECKS.append({
        "check": name,
        "passed": bool(condition)
    })

    if not condition:
        raise RuntimeError(name)


def sha256(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def read_json(path):

    return json.loads(
        Path(path).read_text()
    )


def relative(path):

    return str(
        Path(path).resolve().relative_to(ROOT)
    )


def inventory_from(document):

    inventory = {}

    def add(path, digest):

        path = Path(path).resolve()

        if path in inventory:

            check(
                f"Consistent inventory: {relative(path)}",
                inventory[path] == digest
            )

        inventory[path] = digest

    def walk(value):

        if isinstance(value, dict):

            if (
                isinstance(value.get("path"), str)
                and isinstance(value.get("sha256"), str)
            ):

                add(
                    value["path"],
                    value["sha256"]
                )

            for key, item in value.items():

                if (
                    isinstance(item, str)
                    and len(item) == 64
                    and key.startswith(
                        ("experiments/", "dataset/")
                    )
                ):

                    add(key, item)

                elif isinstance(item, (dict, list)):

                    walk(item)

        elif isinstance(value, list):

            for item in value:

                walk(item)

    walk(document)

    return inventory


def verify_inventory(document, source,
                     allow_reconciliation=False):

    inventory = inventory_from(document)

    check(
        f"Inventory recovered: {source}",
        len(inventory) > 0
    )

    for path, expected in inventory.items():

        check(
            f"Artifact exists: {relative(path)}",
            path.is_file()
        )

        actual = sha256(path)

        if actual != expected:

            permitted = (
                allow_reconciliation
                and path == MANIFEST_05B.resolve()
                and expected == OLD_05B
                and actual == NEW_05B
            )

            check(
                f"Exact reconciliation permitted: {relative(path)}",
                permitted
            )

            RECONCILED.append({
                "source_manifest": source,
                "artifact": relative(path),
                "original_sha256": expected,
                "current_sha256": actual
            })

        else:

            check(
                f"Artifact verified: {relative(path)}",
                actual == expected
            )

        VERIFIED[relative(path)] = actual

    return inventory


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 11 | EXTENDED DSHC RESEARCH")
print("06CA | ARTIFACT PROVENANCE RECONCILIATION")
print("=" * 72)

# Preserve any existing reconciliation record.

check(
    "Reconciliation output does not exist",
    not OUTPUT.exists()
)

# Verify the exact regenerated manifest.

check(
    "05B regenerated manifest checksum",
    sha256(MANIFEST_05B) == NEW_05B
)

current_05b = read_json(MANIFEST_05B)

check(
    "Original prediction lock preserved",
    current_05b["prediction_lock_sha256"]
    == ANCHORS["05B_classifier_prediction_lock.json"]
)

check(
    "Original B02 predictions reproduced",
    current_05b["maximum_B02_probability_difference"] == 0
)

check(
    "Held-out gold not loaded during 05B",
    current_05b["gold_outcomes_loaded"] is False
)

check(
    "Held-out performance not evaluated during 05B",
    current_05b["heldout_performance_evaluated"] is False
)

check(
    "Original classifier unchanged",
    current_05b["primary_classifier_changed"] is False
)

check(
    "Frozen artifacts unchanged",
    current_05b["frozen_artifacts_modified"] is False
)

check(
    "No failed 05B validation checks",
    current_05b["failed_validation_checks"] == 0
)

verify_inventory(
    current_05b,
    MANIFEST_05B.name
)

VERIFIED[relative(MANIFEST_05B)] = NEW_05B

print("\nRegenerated 05B artifact inventory: PASS")

# Verify original historical anchors.

inventories = {}

for name, expected in ANCHORS.items():

    path = V / name

    check(
        f"Original anchor exists: {name}",
        path.is_file()
    )

    check(
        f"Original anchor checksum: {name}",
        sha256(path) == expected
    )

    VERIFIED[relative(path)] = expected

    document = read_json(path)

    inventories[name] = verify_inventory(
        document,
        name,
        allow_reconciliation=name.startswith(
            ("05C_", "06B_")
        )
    )

    print(f"{name}: VERIFIED")

# Validate the actual locked prediction files.

prediction_inventory = inventories[
    "05B_classifier_prediction_lock.json"
]

prediction_files = [

    path for path in prediction_inventory

    if path.suffix == ".csv"

    and "05B_classifier_predictions_outer_" in path.name
]

check(
    "Three original prediction files verified",
    len(prediction_files) == 3
)

# Validate the actual locked development embeddings.

embedding_inventory = inventories[
    "06B_development_embedding_lock.json"
]

embedding_files = [

    path for path in embedding_inventory

    if path.suffix == ".npy"
]

check(
    "Three original embedding matrices verified",
    len(embedding_files) == 3
)

# Only the documented 05B discrepancy is permitted.

check(
    "Two historical references reconciled",
    len(RECONCILED) == 2
)

record = {

    "research_name": "DSHC",

    "phase": 11,

    "script": "06CA",

    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),

    "status": "RECONCILED",

    "analysis_role": "EXPLORATORY",

    "reason": (
        "Accidental rerun of 05B before 06C execution"
    ),

    "artifact": relative(MANIFEST_05B),

    "original_sha256": OLD_05B,

    "current_sha256": NEW_05B,

    "reconciled_references": RECONCILED,

    "verified_artifacts": VERIFIED,

    "original_prediction_lock_preserved": True,

    "original_embedding_lock_preserved": True,

    "original_prediction_files_verified": len(
        prediction_files
    ),

    "original_embedding_matrices_verified": len(
        embedding_files
    ),

    "historical_manifests_modified": False,

    "original_serialized_model_byte_identity_established": False,

    "additional_model_training": False,

    "frozen_artifacts_modified": False,

    "checksum_verification_disabled": False,

    "validation_checks": len(CHECKS),

    "failed_validation_checks": 0
}

with OUTPUT.open("x") as handle:

    json.dump(
        record,
        handle,
        indent=2
    )

    handle.write("\n")

print("\n" + "=" * 72)
print("06CA | FINAL RECONCILIATION SUMMARY")
print("=" * 72)

print(
    "Verified artifact paths       :",
    len(VERIFIED)
)

print(
    "Reconciled historical refs    :",
    len(RECONCILED)
)

print(
    "Original prediction files     :",
    len(prediction_files)
)

print(
    "Original embedding matrices   :",
    len(embedding_files)
)

print(
    "Validation checks             :",
    len(CHECKS)
)

print("Failed validation checks      : 0")
print("Historical manifests modified  : NO")
print("Additional model training      : NO")
print("Frozen artifacts modified      : NO")
print("Provenance reconciliation      : COMPLETED")
print("06C verifier integration       : PENDING")

print("\nRECONCILIATION CHECKSUM")
print(sha256(OUTPUT))

print("\n" + "=" * 72)
print("06CA | ARTIFACT RECONCILIATION COMPLETED")
print("=" * 72)
