from pathlib import Path

import ast
import hashlib
import json


ROOT = Path.cwd()

ADV = ROOT / "experiments/advanced_research"

C = ADV / "configs"
V = ADV / "outputs/validated"

BASE = ROOT / "experiments/baselines/scripts"


def check(name, condition):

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


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 13 | ADVANCED DSHC RESEARCH")
print("08A1 | FROZEN DATASET LOADER CONTRACT INSPECTION")
print("=" * 72)


# ============================================================
# 1. VERIFY APPROVED PROTOCOL
# ============================================================

approval_manifest = (

    V / "07D_protocol_approval_manifest.json"
)

check(

    "Approval manifest integrity",

    sha256(approval_manifest)

    == "126bb3222963d9886fb2b0f925eb5a2b"
       "94454009f04eef844e7016735ac44fbb"
)

approval_path = (

    C / "07D_approved_experimental_protocol.json"
)

check(

    "Approved protocol integrity",

    sha256(approval_path)

    == "d4c37d4e2288d3949e74c803d7a12b8ff"
       "ef85a2ca5fd267b66303ace48c9e01a"
)

approval = json.loads(
    approval_path.read_text()
)

for model_id in ["A01", "A02"]:

    check(

        f"Development training authorization: {model_id}",

        approval["model_authorizations"][
            model_id
        ]["development_training"]
    )

check(

    "Held-out outcomes remain prohibited",

    not approval["global_restrictions"][
        "heldout_outcome_access_authorized"
    ]
)

print("Approved experimental protocol: VERIFIED")


# ============================================================
# 2. VERIFY DATASET LOADER SOURCE
# ============================================================

manifest = json.loads(
    approval_manifest.read_text()
)

loader_path = (

    BASE / "dshc_dataset_loader.py"
).resolve()

registered = {

    digest

    for filename, digest in manifest[
        "source_artifacts"
    ].items()

    if Path(filename).resolve() == loader_path
}

check(

    "Unique registered loader checksum",

    len(registered) == 1
)

check(

    "Original dataset loader integrity",

    sha256(loader_path) == next(iter(registered))
)

print("Frozen dataset loader source: VERIFIED")


# ============================================================
# 3. INSPECT DATASET BATCH INTERFACE
# ============================================================

source = loader_path.read_text()

tree = ast.parse(source)

print("\n" + "=" * 72)
print("DATASET BATCH INTERFACE")
print("=" * 72)

for node in tree.body:

    if (

        isinstance(node, ast.ClassDef)

        and node.name == "DatasetBatch"

    ):

        print(

            ast.get_source_segment(
                source,
                node
            )
        )


# ============================================================
# 4. INSPECT LOADER INITIALIZATION AND AUTHORIZATION
# ============================================================

print("\n" + "=" * 72)
print("LOADER INITIALIZATION AND AUTHORIZATION")
print("=" * 72)

for node in tree.body:

    if (

        isinstance(node, ast.ClassDef)

        and node.name == "FrozenDatasetLoader"

    ):

        for method in node.body:

            if (

                isinstance(method, ast.FunctionDef)

                and method.name in [

                    "__init__",

                    "_assert_authorized",

                    "_verified_path",

                    "_read_json",

                    "_read_csv"
                ]

            ):

                print("\nMETHOD:", method.name)

                print(

                    ast.get_source_segment(

                        source,

                        method
                    )
                )


# ============================================================
# 5. RECOVER EXACT PARTITION LOADING RULES
# ============================================================

print("\n" + "=" * 72)
print("ORIGINAL PARTITION LOADING CONTRACT")
print("=" * 72)

for node in tree.body:

    if (

        isinstance(node, ast.ClassDef)

        and node.name == "FrozenDatasetLoader"

    ):

        for method in node.body:

            if (

                isinstance(method, ast.FunctionDef)

                and method.name == "load"

            ):

                print(

                    ast.get_source_segment(

                        source,

                        method
                    )
                )


# ============================================================
# 6. INSPECT ORIGINAL MODEL FITTING INTERFACES
# ============================================================

utilities = [

    "dshc_training_preprocessing.py",

    "dshc_logistic_baseline.py"
]

print("\n" + "=" * 72)
print("ORIGINAL TRAINING UTILITY INTERFACES")
print("=" * 72)

for filename in utilities:

    path = BASE / filename

    check(

        f"Original utility exists: {filename}",

        path.is_file()
    )

    print("\nSOURCE:", filename)

    print("Current checksum:", sha256(path))

    utility_source = path.read_text()

    utility_tree = ast.parse(utility_source)

    for node in utility_tree.body:

        if isinstance(node, ast.FunctionDef):

            print(

                f"{node.name}"

                f"({ast.unparse(node.args)})"
            )

        elif isinstance(node, ast.ClassDef):

            print("\nCLASS:", node.name)

            for method in node.body:

                if isinstance(method, ast.FunctionDef):

                    print(

                        f"  {method.name}"

                        f"({ast.unparse(method.args)})"
                    )


# ============================================================
# 7. RECOVER ORIGINAL TRAINING PARTITION CALLS
# ============================================================

training_path = (

    BASE / "04_tfidf_logistic_classification_baseline.py"
)

check(

    "Original baseline script exists",

    training_path.is_file()
)

training_source = training_path.read_text()

training_tree = ast.parse(training_source)

print("\n" + "=" * 72)
print("ORIGINAL TRAINING PARTITION CALLS")
print("=" * 72)

calls = []

for node in ast.walk(training_tree):

    if (

        isinstance(node, ast.Call)

        and isinstance(node.func, ast.Attribute)

        and node.func.attr == "load"

        and isinstance(node.func.value, ast.Name)

        and node.func.value.id == "loader"

    ):

        calls.append(node)

for node in sorted(

    calls,

    key=lambda item: item.lineno
):

    print("\nLINE:", node.lineno)

    print(

        ast.get_source_segment(

            training_source,

            node
        )
    )


# ============================================================
# 8. RECOVER CONFIGURATION SELECTION AND FITTING
# ============================================================

print("\n" + "=" * 72)
print("ORIGINAL CONFIGURATION SELECTION")
print("=" * 72)

for node in training_tree.body:

    if (

        isinstance(node, ast.FunctionDef)

        and node.name in [

            "select_configuration",

            "fit_model"
        ]

    ):

        print("\nFUNCTION:", node.name)

        print(

            ast.get_source_segment(

                training_source,

                node
            )
        )


# ============================================================
# 9. FINAL STATUS
# ============================================================

print("\n" + "=" * 72)
print("08A1 | FINAL LOADER CONTRACT INSPECTION")
print("=" * 72)

print("Approved protocol integrity : PASS")

print("Original loader integrity   : PASS")

print("Dataset batch inspected     : YES")

print("Partition contract inspected: YES")

print("Original loader calls       :", len(calls))

print("Dataset content loaded      : NO")

print("Development labels loaded   : NO")

print("Held-out outcomes loaded    : NO")

print("Reserved calibration loaded : NO")

print("Model training              : NO")

print("Frozen artifacts modified   : NO")

print("=" * 72)
print("08A1 | LOADER CONTRACT INSPECTION COMPLETED")
print("=" * 72)
