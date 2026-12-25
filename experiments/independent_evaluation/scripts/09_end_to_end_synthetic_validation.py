from pathlib import Path
import ast
import hashlib
import importlib
import json
import math
import sys

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import average_precision_score


ROOT = Path.cwd()

WORK = ROOT / "experiments/independent_evaluation"

FREEZE = (
    ROOT /
    "dataset/preparation/outputs/frozen/DSHC_v1"
)

SCRIPTS = WORK / "scripts"
CONFIG = WORK / "configs"
TABLES = WORK / "outputs/tables"
VALIDATED = WORK / "outputs/validated"

RELEASE_HASH = (
    "a109f60d8e1aec0cf51440acf0724379"
    "ab0724a81796bf8dbb37790d8d81511b"
)

SEED = 2026
REPLICATES = 100

CHECKS = []
SAVED = []
SOURCE_HASHES = {}


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 9 | INDEPENDENT EVALUATION INTEGRATION")
print("09 | END-TO-END SYNTHETIC PIPELINE VALIDATION")
print("=" * 72)


# ----------------------------------------------------------
# 1. General utilities
# ----------------------------------------------------------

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
        path.read_bytes()
    ).hexdigest()


def read_json(path):

    return json.loads(path.read_text())


def save_json(path, data):

    path.write_text(
        json.dumps(data, indent=2, allow_nan=False)
        + "\n"
    )

    SAVED.append(path)


def save_csv(path, frame):

    frame.to_csv(path, index=False)
    SAVED.append(path)


def register_source(path):

    SOURCE_HASHES[
        str(path.relative_to(ROOT))
    ] = sha256(path)


def locate(root, filename):

    matches = list(root.rglob(filename))

    check(
        f"Unique source: {filename}",
        len(matches) == 1
    )

    register_source(matches[0])

    return matches[0]


def rejected(callback):

    try:

        callback()

    except PermissionError:

        return True

    return False


for directory in [CONFIG, TABLES, VALIDATED]:
    directory.mkdir(parents=True, exist_ok=True)


# ----------------------------------------------------------
# 2. Frozen and inherited integrity
# ----------------------------------------------------------

release_path = FREEZE / "DSHC_v1_release_manifest.json"

check(
    "Frozen release manifest checksum",
    sha256(release_path) == RELEASE_HASH
)

inventory = read_json(release_path)["artifacts"]

check(
    "Frozen artifact count",
    len(inventory) == 422
)

for item in inventory:

    path = FREEZE / item["path"]

    check(
        f"Frozen checksum: {item['path']}",
        path.is_file()
        and sha256(path) == item["sha256"]
    )


contract08B = read_json(
    CONFIG /
    "08B_weighted_association_sensitivity_contract.json"
)

check(
    "SA06 sensitivity protocol approved",
    contract08B[
        "sensitivity_convention_approved"
    ] is True
)

manifest08B = read_json(
    VALIDATED /
    "08B_weighted_association_manifest.json"
)

for artifact in manifest08B["exported_artifacts"]:

    path = ROOT / artifact["path"]

    check(
        f"08B inherited checksum: {artifact['path']}",
        sha256(path) == artifact["sha256"]
    )


# ----------------------------------------------------------
# 3. Load registered contracts
# ----------------------------------------------------------

base_contract = read_json(
    CONFIG /
    "02A_reconciled_final_base_model_contract.json"
)

error_contract = read_json(
    CONFIG /
    "03_error_estimator_inference_contract.json"
)

action_contract = read_json(
    CONFIG /
    "04_action_risk_inference_contract.json"
)

association_contract = read_json(
    CONFIG /
    "07_independent_association_contract.json"
)

check(
    "B02 classification threshold preserved",
    base_contract["classification_threshold"] == 0.5
)

check(
    "Primary selective coverage preserved",
    action_contract["primary_coverage"] == 0.8
)

for contract in [
    base_contract,
    error_contract,
    action_contract,
    association_contract
]:

    for key in [
        "additional_training_authorized",
        "independent_prediction_authorized",
        "reserved_calibration_access_authorized",
        "outer_test_access_authorized"
    ]:

        check(
            f"Protected authorization: {key}",
            contract[key] is False
        )


# ----------------------------------------------------------
# 4. Recover reusable utilities
# ----------------------------------------------------------

for directory in (
    ROOT / "experiments"
).glob("*/scripts"):

    sys.path.insert(0, str(directory))


def import_utility(root, filename):

    path = locate(root, filename)

    sys.path.insert(0, str(path.parent))

    module = importlib.import_module(path.stem)

    check(
        f"Imported utility identity: {filename}",
        Path(module.__file__).resolve()
        == path.resolve()
    )

    return module


preprocessing = import_utility(
    ROOT / "experiments",
    "dshc_training_preprocessing.py"
)

operational = import_utility(
    ROOT / "experiments",
    "dshc_operational_features.py"
)

canonical = import_utility(
    ROOT / "experiments",
    "dshc_canonical_features.py"
)

decision = import_utility(
    ROOT / "experiments",
    "dshc_selective_decision.py"
)

statistical = import_utility(
    FREEZE,
    "dshc_statistical_inference.py"
)

statistical_v2 = import_utility(
    FREEZE,
    "dshc_statistical_inference_v2.py"
)

selective = import_utility(
    FREEZE,
    "dshc_selective_policy_v2.py"
)

evidence = import_utility(
    FREEZE,
    "dshc_selective_policy.py"
)

association = import_utility(
    ROOT / "experiments",
    "dshc_adjusted_association.py"
)


def recover_function(filename, function_name, namespace):

    # Extract only a previously inspected function.
    # Do not execute previous experiment scripts.

    path = SCRIPTS / filename

    register_source(path)

    tree = ast.parse(path.read_text())

    nodes = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
        and node.name == function_name
    ]

    check(
        f"Recovered function: {function_name}",
        len(nodes) == 1
    )

    module = ast.Module(
        body=[nodes[0]],
        type_ignores=[]
    )

    ast.fix_missing_locations(module)

    local = dict(namespace)

    exec(
        compile(
            module,
            str(path),
            "exec"
        ),
        local
    )

    return local[function_name]


# Recover the frozen hierarchical loss implementation.

loss_sources = []

for path in FREEZE.rglob("*.py"):

    tree = ast.parse(path.read_text())

    if any(
        isinstance(node, ast.FunctionDef)
        and node.name == "hierarchical_decision_loss"
        for node in tree.body
    ):

        loss_sources.append(path)

check(
    "Unique hierarchical loss implementation",
    len(loss_sources) == 1
)

loss_module = import_utility(
    FREEZE,
    loss_sources[0].name
)

hierarchical_loss = (
    loss_module.hierarchical_decision_loss
)


# ----------------------------------------------------------
# 5. Synthetic fixture registration
# ----------------------------------------------------------

taxonomy = read_json(
    locate(
        FREEZE,
        "03_hierarchical_taxonomy.json"
    )
)

feature_definition = read_json(
    locate(
        FREEZE,
        "07_text_feature_definition.json"
    )
)

target_names = (
    taxonomy["parent_target_columns"]
    + taxonomy["child_target_columns"]
)

parent_labels = [
    name.split("__", 1)[1]
    for name in taxonomy["parent_target_columns"]
]

child_labels = [
    name.split("__", 1)[1]
    for name in taxonomy["child_target_columns"]
]

child_to_parent = taxonomy["child_to_parent"]

linguistic_names = feature_definition[
    "feature_columns"
]

check(
    "Registered hierarchy dimensions",
    len(parent_labels) == 9
    and len(child_labels) == 40
)

check(
    "Registered linguistic dimensions",
    len(linguistic_names) == 29
)

fixtures = [
    {
        "text": "The system shall respond within two seconds.",
        "gold": ["PE.TBE"],
        "non_conformance": 0
    },
    {
        "text": "The application must prevent unauthorized access.",
        "gold": ["SE.ACC"],
        "non_conformance": 0
    },
    {
        "text": "The service should usually be available.",
        "gold": ["RE.AVA"],
        "non_conformance": 1
    },
    {
        "text": "The software shall calculate the correct total.",
        "gold": ["FS.COR"],
        "non_conformance": 0
    },
    {
        "text": "The application should be fast and secure.",
        "gold": ["PE.TBE", "SE.ACC"],
        "non_conformance": 1
    },
    {
        "text": "The system must recover data after a failure.",
        "gold": ["RE.REC"],
        "non_conformance": 0
    },
    {
        "text": "The interface should be easy to operate.",
        "gold": ["IC.OPE"],
        "non_conformance": 1
    },
    {
        "text": "The software shall support modification.",
        "gold": ["MN.MOD"],
        "non_conformance": 0
    }
]

texts = [item["text"] for item in fixtures]

n = len(fixtures)

for item in fixtures:

    check(
        f"Synthetic gold labels: {item['text']}",
        set(item["gold"]).issubset(child_labels)
    )


# Synthetic linguistic fixtures only.
# The empirical feature extractor is not invoked.

linguistic_frame = pd.DataFrame(
    0.0,
    index=range(n),
    columns=linguistic_names
)

for i, text in enumerate(texts):

    words = text.lower().split()

    values = {
        "word_count": len(words),
        "character_count": len(text),
        "contains_shall": int("shall" in words),
        "contains_must": int("must" in words),
        "contains_mandatory_modal": int(
            "shall" in words or "must" in words
        ),
        "contains_weak_modal": int("should" in words),
        "contains_and": int("and" in words),
        "missing_mandatory_modal": int(
            "shall" not in words and "must" not in words
        )
    }

    for threshold in [10, 20, 30, 50]:

        values[
            f"word_count_above_{threshold}"
        ] = int(len(words) > threshold)

    for name, value in values.items():

        if name in linguistic_frame.columns:

            linguistic_frame.loc[i, name] = value

linguistic = linguistic_frame.to_numpy(dtype=float)


# ----------------------------------------------------------
# 6. Recover validated synthetic inference functions
# ----------------------------------------------------------

predict_base = recover_function(
    "02C_partition_bound_inference_adapter.py",
    "predict_synthetic",
    {
        "np": np,
        "SYNTHETIC_TEXTS": tuple(texts),

        "restore_full_probabilities":
            preprocessing.restore_full_probabilities,

        "threshold_probabilities":
            preprocessing.threshold_probabilities
    }
)

reconstruct_features = recover_function(
    "03A_operational_feature_reconstruction.py",
    "reconstruct_features",
    {
        "build_features": operational.build_features,
        "canonicalize": canonical.canonicalize
    }
)

predict_action_risk = recover_function(
    "04_independent_action_risk_integration.py",
    "predict_synthetic_action_risk",
    {"np": np}
)


# ----------------------------------------------------------
# 7. Registered model loading
# ----------------------------------------------------------

MODEL_PROFILES = []


def load_registered(contract, identity, fold, identity_key):

    matches = [
        item for item in contract["registered_models"]
        if item[identity_key] == identity
        and item["outer_fold"] == fold
    ]

    check(
        f"Unique model registration: {identity}/{fold}",
        len(matches) == 1
    )

    record = matches[0]

    path = ROOT / record["model_path"]

    check(
        f"Model checksum: {identity}/{fold}",
        sha256(path) == record["model_sha256"]
    )

    model = joblib.load(path)

    MODEL_PROFILES.append({
        "model": identity,
        "outer_fold": fold,
        "model_path": record["model_path"],
        "checksum_verified": True
    })

    return model, record


def validate_probability(name, values, shape):

    values = np.asarray(values, dtype=float)

    check(
        f"{name}: probability shape",
        values.shape == shape
    )

    check(
        f"{name}: probability range",
        np.isfinite(values).all()
        and np.all((values >= 0) & (values <= 1))
    )

    return values


def candidate_value(candidates, action):

    if isinstance(candidates, dict):

        aliases = [
            action,
            action.lower(),
            f"{action.lower()}_candidate",
            f"{action.lower()}_labels",
            f"{action.lower()}_prediction"
        ]

        for key in aliases:

            if key in candidates:

                return set(candidates[key])

    if isinstance(candidates, (tuple, list)):

        if len(candidates) == 2:

            return set(
                candidates[0 if action == "FINE" else 1]
            )

    raise RuntimeError(
        f"Unrecognized candidate interface: {candidates}"
    )


def loss_value(gold, prediction):

    result = hierarchical_loss(
        gold,
        prediction,
        child_to_parent
    )

    if isinstance(result, dict):

        result = result["loss"]

    value = float(result)

    if not np.isfinite(value) or not 0 <= value <= 1:

        raise RuntimeError("Invalid hierarchical loss")

    return value


# ----------------------------------------------------------
# 8. End-to-end prediction for three outer folds
# ----------------------------------------------------------

prediction_rows = []
policy_rows = []

for fold in [1, 2, 3]:

    print(f"\nOuter fold {fold} | Pipeline integration")

    b02, _ = load_registered(
        base_contract, "B02", fold, "model_id"
    )

    d02, _ = load_registered(
        base_contract, "D02", fold, "model_id"
    )

    check(
        f"Fold {fold}: B02 role guard",
        rejected(
            lambda: predict_base(
                None, b02, "B02", "outer_test"
            )
        )
    )

    check(
        f"Fold {fold}: D02 role guard",
        rejected(
            lambda: predict_base(
                None, d02, "D02", "calibration"
            )
        )
    )

    probabilities, predictions = predict_base(
        None, b02, "B02", "synthetic"
    )

    defect_p, _ = predict_base(
        None, d02, "D02", "synthetic"
    )

    probabilities = validate_probability(
        f"B02/{fold}",
        probabilities,
        (n, 49)
    )

    defect_p = validate_probability(
        f"D02/{fold}",
        defect_p,
        (n,)
    )

    predictions = np.asarray(predictions)

    check(
        f"Fold {fold}: B02 threshold reproduction",
        np.array_equal(
            predictions,
            (probabilities >= 0.5).astype(int)
        )
    )

    trainable = np.tile(
        np.asarray(b02.trainable),
        (n, 1)
    )

    prevalence = preprocessing.prevalence_probabilities(
        b02.profile,
        n
    )

    e03, e03_record = load_registered(
        error_contract, "E03", fold, "estimator"
    )

    e04, e04_record = load_registered(
        error_contract, "E04", fold, "estimator"
    )

    features = reconstruct_features(
        probabilities,
        trainable,
        prevalence,
        linguistic,
        defect_p,
        target_names,
        linguistic_names,
        e03_record["feature_columns"],
        e04_record["feature_columns"]
    )

    check(
        f"Fold {fold}: conventional feature dimensions",
        features["E03"].shape == (n, 155)
    )

    check(
        f"Fold {fold}: defect feature dimensions",
        features["E04"].shape == (n, 156)
    )

    check(
        f"Fold {fold}: matched conventional features",
        np.allclose(
            features["E03"].to_numpy(),
            features["E04"][
                features["E03"].columns
            ].to_numpy(),
            rtol=0,
            atol=0
        )
    )

    e03_p = validate_probability(
        f"E03/{fold}",

        e03.predict_proba(
            features["E03"],
            role="synthetic",
            outer_fold=fold
        ),

        (n,)
    )

    e04_p = validate_probability(
        f"E04/{fold}",

        e04.predict_proba(
            features["E04"],
            role="synthetic",
            outer_fold=fold
        ),

        (n,)
    )

    # Candidate construction is prediction-only.

    fine_candidates = []
    parent_candidates = []
    predicted_children = []

    for i in range(n):

        parents = {
            label
            for label, value in zip(
                parent_labels,
                predictions[i, :9]
            )
            if value == 1
        }

        children = {
            label
            for label, value in zip(
                child_labels,
                predictions[i, 9:]
            )
            if value == 1
        }

        candidates = selective.construct_action_candidates(
            parents,
            children,
            child_to_parent
        )

        fine_candidates.append(
            candidate_value(candidates, "FINE")
        )

        parent_candidates.append(
            candidate_value(candidates, "PARENT")
        )

        predicted_children.append(children)

    fine_eligible = np.asarray(
        [bool(value) for value in predicted_children]
    )

    parent_eligible = np.asarray(
        [bool(value) for value in parent_candidates]
    )

    action_scores = {}

    for model_id, estimator, eligible in [
        ("AR01", "E03", fine_eligible),
        ("AR02", "E03", parent_eligible),
        ("AR03", "E04", fine_eligible),
        ("AR04", "E04", parent_eligible)
    ]:

        bundle, record = load_registered(
            action_contract,
            model_id,
            fold,
            "model_id"
        )

        check(
            f"{model_id}/{fold}: feature registration",
            record["estimator"] == estimator
        )

        raw, clipped = predict_action_risk(
            bundle,
            features[estimator],
            eligible,
            fold,
            "synthetic"
        )

        check(
            f"{model_id}/{fold}: ineligible risk undefined",
            np.isnan(clipped[~eligible]).all()
        )

        check(
            f"{model_id}/{fold}: eligible risk valid",
            np.isfinite(clipped[eligible]).all()
            and np.all(
                (clipped[eligible] >= 0)
                & (clipped[eligible] <= 1)
            )
        )

        action_scores[model_id] = clipped

    ids = np.asarray([
        f"SYN09_{fold}_{i:03d}"
        for i in range(n)
    ])

    policies = {}

    for policy, fine_model, parent_model in [
        ("S04", "AR01", "AR02"),
        ("S05", "AR03", "AR04")
    ]:

        policies[policy] = decision.choose_actions(
            action_scores[fine_model],
            action_scores[parent_model],
            fine_eligible,
            parent_eligible,
            ids,
            policy,
            "synthetic"
        )

    # Gold labels enter only after operational
    # scores and preferred decisions are computed.

    gold_sets = [
        set(item["gold"])
        for item in fixtures
    ]

    fine_losses = np.asarray([
        loss_value(gold_sets[i], fine_candidates[i])
        if fine_eligible[i] else np.nan
        for i in range(n)
    ])

    parent_losses = np.asarray([
        loss_value(gold_sets[i], parent_candidates[i])
        if parent_eligible[i] else np.nan
        for i in range(n)
    ])

    automated = fine_eligible | parent_eligible

    for policy, decisions in policies.items():

        for coverage in [0.25, 0.50, 0.80, 1.00]:

            selection = decision.apply_coverage_budget(
                decisions,
                coverage,
                "synthetic"
            )

            risk = decision.realized_selective_risk(
                selection,
                fine_losses,
                parent_losses,
                fine_eligible,
                parent_eligible,
                "synthetic"
            )

            if isinstance(risk, dict):

                risk = risk.get(
                    "risk",
                    risk.get("selective_risk")
                )

            risk = float(risk)

            required = math.ceil(n * coverage)

            feasible = automated.sum() >= required

            check(
                f"{policy}/{fold}/{coverage}: feasibility",
                np.isfinite(risk)
                if feasible
                else np.isnan(risk)
            )

            policy_rows.append({
                "outer_fold": fold,
                "policy": policy,
                "coverage": coverage,
                "eligible_records": int(automated.sum()),
                "required_records": required,
                "feasible": bool(feasible),
                "risk": risk
            })

    for i in range(n):

        gold = gold_sets[i]

        gold_indices = [
            child_labels.index(label) + 9
            for label in gold
        ]

        row = {
            "requirementID": ids[i],
            "outer_fold": fold,
            "leakage_group": f"SYN_{fold}_{i // 2}",

            "non_conformance":
                fixtures[i]["non_conformance"],

            "child_exact_set_error": int(
                predicted_children[i] != gold
            ),

            "log_word_count":
                float(np.log1p(len(texts[i].split()))),

            "gold_child_cardinality":
                len(gold),

            "mean_gold_label_training_prevalence":
                float(
                    prevalence[i, gold_indices].mean()
                ),

            "any_training_absent_gold_label":
                int(
                    not trainable[
                        i, gold_indices
                    ].all()
                ),

            "D02_probability": defect_p[i],
            "E03_probability": e03_p[i],
            "E04_probability": e04_p[i],

            "fine_eligible": bool(fine_eligible[i]),
            "parent_eligible": bool(parent_eligible[i]),
            "automated_eligible": bool(automated[i])
        }

        for model_id, scores in action_scores.items():

            row[model_id] = scores[i]

        for policy, decisions in policies.items():

            action = str(
                decisions["preferred_action"][i]
            ).upper()

            row[f"{policy}_action"] = action

            row[f"{policy}_risk"] = (
                decisions["preferred_risk"][i]
            )

            if action == "FINE":

                row[f"{policy}_loss"] = fine_losses[i]

            elif action == "PARENT":

                row[f"{policy}_loss"] = parent_losses[i]

            else:

                row[f"{policy}_loss"] = np.nan

        prediction_rows.append(row)


# ----------------------------------------------------------
# 9. Integrated synthetic statistical inference
# ----------------------------------------------------------

frame = pd.DataFrame(prediction_rows)

policy_frame = pd.DataFrame(policy_rows)

check(
    "Complete pipeline model count",
    len(MODEL_PROFILES) == 24
)

check(
    "Complete synthetic population",
    len(frame) == 3 * n
    and frame["requirementID"].is_unique
)

groups = frame["leakage_group"].to_numpy()
strata = frame["outer_fold"].to_numpy()

controls = association_contract[
    "core_adjustment_covariates"
]


def h1_statistic(indices):

    sample = frame.iloc[
        indices
    ].reset_index(drop=True)

    result = association.fit_adjusted(
        sample,
        "non_conformance",
        "child_exact_set_error",
        controls,
        fold_indicators=True
    )

    if result["status"] != "ESTIMABLE":

        return np.nan

    return result["risk_difference"]


def h2_statistic(indices):

    sample = frame.iloc[indices]

    y = sample["child_exact_set_error"]

    if y.nunique() != 2:

        return np.nan

    return (
        average_precision_score(
            y,
            sample["E04_probability"]
        )
        -
        average_precision_score(
            y,
            sample["E03_probability"]
        )
    )


bootstrap_rows = []

for confidence in [0.95, 1 - 0.05 / 3]:

    arguments = {
        "n_bootstrap": REPLICATES,
        "confidence": confidence,
        "seed": SEED,
        "minimum_valid_fraction": 0.95
    }

    for hypothesis, statistic in [
        ("H1", h1_statistic),
        ("H2", h2_statistic)
    ]:

        summary, values = (
            statistical.paired_cluster_bootstrap(
                groups,
                strata,
                statistic,
                **arguments
            )
        )

        check(
            f"{hypothesis}: valid replicate accounting",
            len(values) == summary["valid_replicates"]
            and (
                summary["valid_replicates"]
                + summary["undefined_replicates"]
                == REPLICATES
            )
        )

        bootstrap_rows.append({
            "hypothesis": hypothesis,
            "confidence": confidence,
            **summary
        })

    summary, values = (
        statistical_v2.paired_fixed_budget_risk_difference(
            frame["S04_loss"].to_numpy(),
            frame["S05_loss"].to_numpy(),
            frame["S04_risk"].to_numpy(),
            frame["S05_risk"].to_numpy(),
            frame["automated_eligible"].to_numpy(),
            frame["automated_eligible"].to_numpy(),
            frame["requirementID"].to_numpy(),
            groups,
            strata,
            coverage=0.8,
            **arguments
        )
    )

    check(
        "H3 valid replicate accounting",
        len(values) == summary["valid_replicates"]
        and (
            summary["valid_replicates"]
            + summary["undefined_replicates"]
            == REPLICATES
        )
    )

    bootstrap_rows.append({
        "hypothesis": "H3",
        "confidence": confidence,
        **summary
    })


# ----------------------------------------------------------
# 10. Synthetic evidence classifications
# ----------------------------------------------------------

bootstrap_frame = pd.DataFrame(bootstrap_rows)

decision_profiles = []

minimum_effects = {
    "H1": 0.03,
    "H2": 0.03,
    "H3": 0.02
}

for row in bootstrap_rows:

    if not np.isclose(
        row["confidence"],
        1 - 0.05 / 3
    ):

        continue

    hypothesis = row["hypothesis"]

    classification = evidence.classify_evidence(
        row["point_estimate"],
        row["ci_lower"],
        row["ci_upper"],
        minimum_effects[hypothesis]
    )

    decision_profiles.append({
        "hypothesis": hypothesis,

        "point_estimate":
            row["point_estimate"],

        "adjusted_ci_lower":
            row["ci_lower"],

        "adjusted_ci_upper":
            row["ci_upper"],

        "evidence": classification,

        "interpretation":
            "SYNTHETIC_INTEGRATION_ONLY",

        "scientific_hypothesis_tested": False
    })

primary_policies = policy_frame.loc[
    policy_frame["coverage"] == 0.8
]

primary_feasible = bool(
    primary_policies["feasible"].all()
)

h3_points = bootstrap_frame.loc[
    bootstrap_frame["hypothesis"] == "H3",
    "point_estimate"
]

check(
    "Primary coverage feasibility reconciliation",
    np.isfinite(h3_points).all()
    if primary_feasible
    else np.isnan(h3_points).all()
)


# ----------------------------------------------------------
# 11. Output artifacts
# ----------------------------------------------------------

save_csv(
    TABLES / "09_synthetic_model_profiles.csv",
    pd.DataFrame(MODEL_PROFILES)
)

save_csv(
    TABLES / "09_synthetic_pipeline_predictions.csv",
    frame
)

save_csv(
    TABLES / "09_synthetic_selective_evaluation.csv",
    policy_frame
)

save_csv(
    TABLES / "09_synthetic_statistical_inference.csv",
    bootstrap_frame
)

save_csv(
    TABLES / "09_synthetic_evidence_classifications.csv",
    pd.DataFrame(decision_profiles)
)

contract = {
    "research_name": "DSHC",
    "phase": 9,
    "script": "09",

    "synthetic_requirements_per_fold": n,
    "outer_folds": 3,
    "synthetic_prediction_records": len(frame),

    "registered_models_loaded": len(MODEL_PROFILES),

    "primary_classifier": "B02",
    "primary_defect_predictor": "D02",
    "primary_error_comparison": ["E03", "E04"],
    "primary_selective_comparison": ["S04", "S05"],
    "primary_coverage": 0.8,

    "end_to_end_primary_pipeline":
        "SYNTHETIC_VALIDATED",

    "linguistic_inputs":
        "SYNTHETIC_FIXTURES",

    "gold_operational_inputs": False,

    "synthetic_primary_coverage_feasible":
        primary_feasible,

    "synthetic_undefined_results_preserved": True,

    "scientific_evidence_rules_integrated": True,

    "full_H3_secondary_success_constraints":
        "VALIDATED_SEPARATELY_IN_08A",

    "secondary_policy_and_recalibration_integration":
        "VALIDATED_SEPARATELY",

    "additional_empirical_model_training": False,

    "empirical_data_loaded": False,

    "primary_hypotheses_tested": False,

    "reserved_calibration_access_authorized": False,

    "outer_test_access_authorized": False,

    "source_artifacts": SOURCE_HASHES,

    "frozen_artifacts_modified": False
}

save_json(
    CONFIG /
    "09_end_to_end_synthetic_validation_contract.json",
    contract
)


# ----------------------------------------------------------
# 12. Final frozen and model integrity
# ----------------------------------------------------------

for item in inventory:

    check(
        f"Final frozen checksum: {item['path']}",
        sha256(FREEZE / item["path"])
        == item["sha256"]
    )

check(
    "Final frozen release manifest",
    sha256(release_path) == RELEASE_HASH
)

for model_contract in [
    base_contract,
    error_contract,
    action_contract
]:

    for record in model_contract["registered_models"]:

        check(
            f"Final model checksum: {record['model_path']}",
            sha256(ROOT / record["model_path"])
            == record["model_sha256"]
        )

save_csv(
    VALIDATED /
    "09_end_to_end_validation_checks.csv",
    pd.DataFrame(CHECKS)
)

save_json(
    VALIDATED /
    "09_end_to_end_synthetic_validation_manifest.json",

    {
        "phase": 9,
        "script": "09",
        "validation_checks": len(CHECKS),
        "failed_checks": 0,

        "exported_artifacts": [
            {
                "path": str(path.relative_to(ROOT)),
                "sha256": sha256(path)
            }
            for path in SAVED
        ],

        "empirical_evaluation_performed": False,
        "hypotheses_tested": False
    }
)


# ----------------------------------------------------------
# 13. Final summary
# ----------------------------------------------------------

print("\n" + "=" * 72)
print("09 | FINAL END-TO-END SYNTHETIC SUMMARY")
print("=" * 72)

print(
    f"Frozen artifacts verified    : {len(inventory)}"
)

print(
    f"Registered models loaded     : {len(MODEL_PROFILES)}"
)

print(
    f"Synthetic requirements       : {n}"
)

print(
    f"Synthetic prediction records : {len(frame)}"
)

print(
    f"Selective policy evaluations : {len(policy_frame)}"
)

print(
    f"Statistical inference jobs   : {len(bootstrap_frame)}"
)

print(
    f"Validation checks            : {len(CHECKS)}"
)

print("Failed validation checks     : 0")

print("\nSYNTHETIC COVERAGE PROFILES")

print(
    primary_policies.to_string(index=False)
)

print("\nSYNTHETIC INFERENCE RESULTS")

print(
    bootstrap_frame[[
        "hypothesis",
        "confidence",
        "point_estimate",
        "valid_replicates",
        "interval_available"
    ]].to_string(index=False)
)

print("\nRESEARCH STATUS")

statuses = [
    ("Base model inference", "VALIDATED"),
    ("Operational feature reconstruction", "VALIDATED"),
    ("Defect-informed error prediction", "VALIDATED"),
    ("Action-risk inference", "VALIDATED"),
    ("Matched selective decisions", "VALIDATED"),
    ("Statistical inference interfaces", "VALIDATED"),
    ("Scientific evidence rules", "INTEGRATED"),
    ("Primary specifications", "PRESERVED"),
    ("End-to-end synthetic pipeline", "COMPLETED"),
    ("Empirical evaluation", "NOT PERFORMED"),
    ("Primary hypotheses H1/H2/H3", "UNTESTED"),
    ("Guarded empirical loader", "PENDING"),
    ("Reserved calibration access", "BLOCKED"),
    ("Outer test access", "BLOCKED"),
    ("Frozen artifacts modified", "NO")
]

for name, status in statuses:

    print(f"{name:37s}: {status}")

print("\n" + "=" * 72)
print("09 | END-TO-END SYNTHETIC VALIDATION COMPLETED")
print("=" * 72)

