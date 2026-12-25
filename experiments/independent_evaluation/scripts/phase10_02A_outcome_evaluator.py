from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import sys

import numpy as np
import pandas as pd


ROOT = Path.cwd()

WORK = ROOT / "experiments/independent_evaluation"

SCRIPTS = WORK / "scripts"
CONFIGS = WORK / "configs"
TABLES = WORK / "outputs/tables"
VALIDATED = WORK / "outputs/validated"

FREEZE = (
    ROOT /
    "dataset/preparation/outputs/frozen/DSHC_v1"
)

RELEASE = FREEZE / "DSHC_v1_release_manifest.json"

PREDICTION_RUNNER = (
    SCRIPTS / "phase10_02_outer_test_runner.py"
)

PREDICTION_CONTRACT = (
    CONFIGS /
    "phase10_02_outer_test_runner_contract.json"
)

PREDICTION_MANIFEST = (
    VALIDATED /
    "phase10_outer_test_prediction_manifest.json"
)

OUTCOME_CONTRACT = (
    CONFIGS /
    "phase10_02A_outcome_evaluation_contract.json"
)

OUTCOME_MANIFEST = (
    VALIDATED /
    "phase10_outer_test_outcome_manifest.json"
)

TEST_AUTH = (
    CONFIGS /
    "11_test_execution_authorization.json"
)

OUTCOME_DIR = WORK / "outputs/validated/outer_test"

KEYS = [
    "requirementID",
    "projectID",
    "leakage_group"
]

EXPECTED_COUNTS = {
    1: 562,
    2: 507,
    3: 657
}

COSTS = [0.25, 0.50, 0.75]

OPERATIONAL_COVARIATES = [
    "word_count",
    "log_word_count",
    "contains_mandatory_modal",
    "contains_weak_modal",
    "contains_and"
]

CORE_CONTROLS = [
    "log_word_count",
    "gold_child_cardinality",
    "mean_gold_label_training_prevalence",
    "any_training_absent_gold_label"
]

CHECKS = []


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


def read_json(path):

    return json.loads(
        Path(path).read_text(encoding="utf-8")
    )


def resolve(path):

    path = Path(path)

    if not path.is_absolute():
        path = ROOT / path

    return path.resolve()


def relative(path):

    return str(
        Path(path).resolve().relative_to(ROOT)
    )


def load_module(name, path):

    spec = importlib.util.spec_from_file_location(
        name,
        path
    )

    module = importlib.util.module_from_spec(spec)

    sys.modules[name] = module

    spec.loader.exec_module(module)

    return module


def read_csv(path):

    return pd.read_csv(
        path,
        dtype={key: str for key in KEYS}
    )


def save_exclusive(path, frame):

    with Path(path).open("x", encoding="utf-8") as handle:

        frame.to_csv(handle, index=False)


def boolean(value):

    if value in [True, 1, "True", "1"]:
        return True

    if value in [False, 0, "False", "0"]:
        return False

    raise ValueError(f"Invalid Boolean: {value}")


# ==========================================================
# Verify inherited implementation and frozen schema
# ==========================================================

def recover_protocol():

    check(
        "Frozen release checksum verified",
        sha256(RELEASE) ==
        "a109f60d8e1aec0cf51440acf0724379a"
        "b0724a81796bf8dbb37790d8d81511b"
    )

    release = read_json(RELEASE)

    inventory = {
        Path(item["path"]): item["sha256"]
        for item in release["artifacts"]
    }

    def find_frozen(name):

        matches = [
            path for path in inventory
            if path.name == name
        ]

        check(
            f"Unique frozen artifact: {name}",
            len(matches) == 1
        )

        path = FREEZE / matches[0]

        check(
            f"Frozen artifact verified: {name}",
            sha256(path) == inventory[matches[0]]
        )

        return path

    taxonomy_path = find_frozen(
        "03_hierarchical_taxonomy.json"
    )

    feature_path = find_frozen(
        "07_text_feature_definition.json"
    )

    taxonomy = read_json(taxonomy_path)

    features = read_json(feature_path)[
        "feature_columns"
    ]

    required_features = set(
        OPERATIONAL_COVARIATES
    ) - {"log_word_count"}

    missing = required_features - set(features)

    if missing:

        print("Available linguistic features:", features)
        print("Unresolved covariates:", sorted(missing))

    check(
        "All operational H1 features registered",
        not missing
    )

    child_columns = taxonomy["child_target_columns"]
    parent_columns = taxonomy["parent_target_columns"]

    child_to_parent = taxonomy["child_to_parent"]

    check(
        "Frozen taxonomy dimensions preserved",
        len(child_columns) == 40
        and len(parent_columns) == 9
    )

    check(
        "Child taxonomy mapping reconciled",
        {
            name.removeprefix("child__")
            for name in child_columns
        } == set(child_to_parent)
    )

    contract = read_json(PREDICTION_CONTRACT)

    check(
        "Prediction runner implementation registered",
        contract["outer_test_runner_implemented"] is True
    )

    for path, digest in contract["source_artifacts"].items():

        check(
            f"Inherited runner source verified: {path}",
            sha256(resolve(path)) == digest
        )

    runner = load_module(
        "dshc_phase10_prediction_runner",
        PREDICTION_RUNNER
    )

    calibration, primary, loader_module = (
        runner.recover_modules()
    )

    _, hierarchical_loss = (
        calibration.recover_calibration_utilities(
            primary
        )
    )

    return (
        taxonomy,
        hierarchical_loss,
        loader_module
    )


# ==========================================================
# Construct held-out evaluation supervision
# ==========================================================

def parse_labels(value):

    labels = json.loads(value)

    if not isinstance(labels, list):
        raise ValueError("Candidate must be a JSON list")

    if len(labels) != len(set(labels)):
        raise ValueError("Duplicate candidate labels")

    return set(labels)


def build_supervision(
    predictions,
    covariates,
    targets,
    taxonomy,
    hierarchical_loss
):

    predictions = predictions.reset_index(drop=True)

    covariates = covariates.reset_index(drop=True)

    metadata = targets["metadata"].reset_index(drop=True)

    gold = targets[
        "classification_targets"
    ].reset_index(drop=True)

    defect = targets[
        "defect_targets"
    ].reset_index(drop=True)

    n = len(predictions)

    check(
        "Evaluation population aligned",
        len(covariates) == n
        and len(metadata) == n
        and len(gold) == n
        and len(defect) == n
    )

    for name, frame in [
        ("covariates", covariates),
        ("targets", metadata)
    ]:

        check(
            f"Exact metadata alignment: {name}",
            predictions[KEYS].astype(str).equals(
                frame[KEYS].astype(str)
            )
        )

    child_columns = taxonomy["child_target_columns"]
    parent_columns = taxonomy["parent_target_columns"]

    mapping = taxonomy["child_to_parent"]

    check(
        "Gold classification schema preserved",
        gold.columns.tolist()
        == parent_columns + child_columns
    )

    gold_children = gold[
        child_columns
    ].to_numpy(dtype=int)

    predicted_children = predictions[
        [
            f"pred__{label}"
            for label in child_columns
        ]
    ].to_numpy(dtype=int)

    prevalence = predictions[
        [
            f"prevalence__{label}"
            for label in child_columns
        ]
    ].to_numpy(dtype=float)

    check(
        "Valid binary classification targets",
        np.isin(gold_children, [0, 1]).all()
        and np.isin(predicted_children, [0, 1]).all()
    )

    check(
        "Training prevalence values valid",
        np.isfinite(prevalence).all()
        and np.all(
            (prevalence >= 0)
            & (prevalence <= 1)
        )
    )

    cardinality = gold_children.sum(axis=1)

    check(
        "Primary gold child sets nonempty",
        np.all(cardinality > 0)
    )

    output = predictions.copy()

    for column in OPERATIONAL_COVARIATES:

        output[column] = covariates[column]

    output["child_exact_set_error"] = (
        gold_children != predicted_children
    ).any(axis=1).astype(int)

    output["non_conformance"] = defect.astype(int)

    output["gold_child_cardinality"] = cardinality

    output["mean_gold_label_training_prevalence"] = (
        (gold_children * prevalence).sum(axis=1)
        / cardinality
    )

    output["any_training_absent_gold_label"] = (
        (gold_children == 1)
        & (prevalence == 0)
    ).any(axis=1).astype(int)

    for label in parent_columns + child_columns:

        output[f"gold__{label}"] = gold[label]

    raw_child_names = [
        label.removeprefix("child__")
        for label in child_columns
    ]

    gold_sets = []
    loss_rows = []

    for i in range(n):

        gold_set = {
            raw_child_names[j]
            for j in np.flatnonzero(gold_children[i])
        }

        predicted_set = {
            raw_child_names[j]
            for j in np.flatnonzero(predicted_children[i])
        }

        fine = parse_labels(
            predictions.iloc[i]["FINE_candidate"]
        )

        parent = parse_labels(
            predictions.iloc[i]["PARENT_candidate"]
        )

        child_only = parse_labels(
            predictions.iloc[i]["CHILD_ONLY_candidate"]
        )

        check(
            f"Record {i}: child candidate reproduced",
            child_only == predicted_set
        )

        check(
            f"Record {i}: FINE eligibility reproduced",
            boolean(predictions.iloc[i]["fine_eligible"])
            == bool(predicted_set)
        )

        check(
            f"Record {i}: PARENT eligibility reproduced",
            boolean(predictions.iloc[i]["parent_eligible"])
            == bool(parent)
        )

        candidates = {
            "FINE": (
                fine,
                bool(predicted_set)
            ),
            "PARENT": (
                parent,
                bool(parent)
            ),
            "CHILD_ONLY": (
                child_only,
                True
            )
        }

        gold_sets.append(
            json.dumps(sorted(gold_set))
        )

        record = {}

        for action, (candidate, eligible) in (
            candidates.items()
        ):

            for cost in COSTS:

                suffix = f"{int(cost * 100):02d}"

                if eligible:

                    loss = hierarchical_loss(
                        gold_set,
                        candidate,
                        mapping,
                        backoff_cost=cost
                    )["loss"]

                    check(
                        f"Record {i}/{action}/{cost}: "
                        "bounded hierarchical loss",
                        0 <= loss <= 1
                    )

                else:
                    loss = np.nan

                record[
                    f"loss_{action}_{suffix}"
                ] = loss

        loss_rows.append(record)

    output["gold_children"] = gold_sets

    losses = pd.DataFrame(loss_rows)

    return pd.concat(
        [output, losses],
        axis=1
    )


# ==========================================================
# Evaluate locked selective decisions
# ==========================================================

def evaluate_policies(
    supervision,
    jobs,
    decisions,
    taxonomy
):

    supervision = supervision.reset_index(drop=True)

    mapping = taxonomy["child_to_parent"]

    child_universe = set(mapping)

    n = len(supervision)

    rows = []
    sensitivities = []

    check(
        "Unique policy jobs",
        jobs["job_id"].is_unique
    )

    check(
        "Complete decision population",
        len(decisions) == n * len(jobs)
    )

    groups = decisions.groupby(
        "job_id",
        sort=False
    )

    for job in jobs.to_dict("records"):

        detail = groups.get_group(
            job["job_id"]
        ).reset_index(drop=True)

        check(
            f"{job['job_id']}: decision identity aligned",
            detail[KEYS].astype(str).equals(
                supervision[KEYS].astype(str)
            )
        )

        valid = boolean(
            job["selection_valid"]
        )

        retained = detail["retained"].to_numpy(
            dtype=int
        )

        check(
            f"{job['job_id']}: retention is binary",
            np.isin(retained, [0, 1]).all()
        )

        retained = retained.astype(bool)

        actions = detail["final_action"].astype(
            str
        ).to_numpy()

        check(
            f"{job['job_id']}: decision consistency",
            np.array_equal(
                retained,
                actions != "REVIEW"
            )
        )

        count = int(retained.sum())

        check(
            f"{job['job_id']}: retained count reproduced",
            count == int(job["retained_records"])
        )

        row = {
            **job,
            "selective_risk": np.nan,
            "loss_sum": np.nan,
            "specificity": np.nan,
            "correct_child_recall": np.nan,
            "backoff_rate": np.nan,
            "review_rate": np.nan,
            "overall_decision_cost": np.nan,
            "emitted_child_count": np.nan,
            "emitted_label_count": np.nan,
            "correct_child_count": np.nan,
            "gold_child_count": int(
                supervision["gold_child_cardinality"].sum()
            ),
            "backoff_count": np.nan
        }

        if not valid:

            check(
                f"{job['job_id']}: infeasible placeholder",
                count == 0
            )

            rows.append(row)

            for backoff_cost in COSTS:

                for review_cost in COSTS:

                    sensitivities.append({
                        "job_id": job["job_id"],
                        "outer_fold": job["outer_fold"],
                        "policy": job["policy"],
                        "backoff_cost": backoff_cost,
                        "review_cost": review_cost,
                        "selection_valid": False,
                        "loss_sum": np.nan,
                        "selective_risk": np.nan,
                        "overall_decision_cost": np.nan
                    })

            continue

        check(
            f"{job['job_id']}: achieved coverage reconciled",
            np.isclose(
                count / n,
                job["actual_coverage"],
                atol=1e-12,
                rtol=0
            )
        )

        loss_sums = {
            cost: 0.0
            for cost in COSTS
        }

        emitted_children = 0
        emitted_total = 0
        correct_children = 0
        backoffs = 0

        child_only_policies = {
            "S00", "S01", "S02", "S03"
        }

        for i in np.flatnonzero(retained):

            action = actions[i]

            if action == "PARENT":

                check(
                    "Parent action restricted to S04/S05",
                    job["policy"] in ["S04", "S05"]
                )

                action_type = "PARENT"
                backoffs += 1

            elif job["policy"] in child_only_policies:

                action_type = "CHILD_ONLY"

            else:

                check(
                    "Valid fine-grained action",
                    action == "FINE"
                )

                action_type = "FINE"

            candidate = parse_labels(
                supervision.iloc[i][
                    f"{action_type}_candidate"
                ]
            )

            gold_set = parse_labels(
                supervision.iloc[i]["gold_children"]
            )

            predicted_children = (
                candidate & child_universe
            )

            emitted_children += len(predicted_children)
            emitted_total += len(candidate)

            correct_children += len(
                predicted_children & gold_set
            )

            for cost in COSTS:

                suffix = f"{int(cost * 100):02d}"

                loss = float(
                    supervision.iloc[i][
                        f"loss_{action_type}_{suffix}"
                    ]
                )

                check(
                    "Selected action loss available",
                    np.isfinite(loss)
                    and 0 <= loss <= 1
                )

                loss_sums[cost] += loss

        primary_loss = loss_sums[0.50]

        row.update({
            "selective_risk": (
                primary_loss / count
                if count else np.nan
            ),
            "loss_sum": primary_loss,
            "specificity": (
                emitted_children / emitted_total
                if emitted_total else np.nan
            ),
            "correct_child_recall": (
                correct_children
                / row["gold_child_count"]
            ),
            "backoff_rate": (
                backoffs / count
                if count else np.nan
            ),
            "review_rate": 1 - count / n,
            "overall_decision_cost": (
                primary_loss + 0.5 * (n - count)
            ) / n,
            "emitted_child_count": emitted_children,
            "emitted_label_count": emitted_total,
            "correct_child_count": correct_children,
            "backoff_count": backoffs
        })

        rows.append(row)

        for backoff_cost in COSTS:

            for review_cost in COSTS:

                loss_sum = loss_sums[backoff_cost]

                sensitivities.append({
                    "job_id": job["job_id"],
                    "outer_fold": job["outer_fold"],
                    "policy": job["policy"],
                    "backoff_cost": backoff_cost,
                    "review_cost": review_cost,
                    "selection_valid": True,
                    "loss_sum": loss_sum,
                    "selective_risk": (
                        loss_sum / count
                        if count else np.nan
                    ),
                    "overall_decision_cost": (
                        loss_sum
                        + review_cost * (n - count)
                    ) / n
                })

    return (
        pd.DataFrame(rows),
        pd.DataFrame(sensitivities)
    )


# ==========================================================
# Controlled complete outcome evaluation fixture
# ==========================================================

def validate_fixture(taxonomy, hierarchical_loss):

    mapping = taxonomy["child_to_parent"]

    child = sorted(mapping)[0]

    parent = mapping[child]

    ids = pd.DataFrame({
        "requirementID": ["SYN1", "SYN2", "SYN3"],
        "projectID": ["P1", "P2", "P3"],
        "leakage_group": ["G1", "G2", "G3"]
    })

    predictions = ids.copy()

    predictions["outer_fold"] = 1

    predictions["FINE_candidate"] = [
        json.dumps([child]),
        json.dumps([parent]),
        json.dumps([])
    ]

    predictions["PARENT_candidate"] = [
        json.dumps([parent]),
        json.dumps([parent]),
        json.dumps([])
    ]

    predictions["CHILD_ONLY_candidate"] = [
        json.dumps([child]),
        json.dumps([]),
        json.dumps([])
    ]

    predictions["fine_eligible"] = [
        True, False, False
    ]

    predictions["parent_eligible"] = [
        True, True, False
    ]

    all_columns = (
        taxonomy["parent_target_columns"]
        + taxonomy["child_target_columns"]
    )

    gold = pd.DataFrame(
        0,
        index=range(3),
        columns=all_columns
    )

    gold[f"child__{child}"] = 1
    gold[f"parent__{parent}"] = 1

    for label in taxonomy["child_target_columns"]:

        predictions[f"pred__{label}"] = (
            [1, 0, 0]
            if label == f"child__{child}"
            else [0, 0, 0]
        )

        predictions[f"prevalence__{label}"] = (
            0.2
            if label == f"child__{child}"
            else 0.0
        )

    covariates = ids.copy()

    covariates["word_count"] = [10, 20, 30]

    covariates["log_word_count"] = np.log1p(
        covariates["word_count"]
    )

    for column in OPERATIONAL_COVARIATES[2:]:

        covariates[column] = [0, 1, 0]

    supervision = build_supervision(
        predictions,
        covariates,
        {
            "metadata": ids,
            "classification_targets": gold,
            "defect_targets": pd.Series([0, 1, 1])
        },
        taxonomy,
        hierarchical_loss
    )

    check(
        "Exact-set error fixture",
        supervision["child_exact_set_error"].tolist()
        == [0, 1, 1]
    )

    check(
        "Gold training prevalence fixture",
        np.allclose(
            supervision[
                "mean_gold_label_training_prevalence"
            ],
            0.2
        )
    )

    check(
        "Exact FINE loss fixture",
        supervision.loc[0, "loss_FINE_50"] == 0.0
    )

    check(
        "Parent backoff loss fixture",
        supervision.loc[1, "loss_PARENT_50"] == 0.5
    )

    check(
        "Empty child prediction loss fixture",
        supervision.loc[2, "loss_CHILD_ONLY_50"] == 1.0
    )

    job_rows = []
    decision_frames = []

    specifications = [
        ("valid", "S04", True, ["FINE", "PARENT", "REVIEW"]),
        ("invalid", "S05", False, ["REVIEW"] * 3),
        ("reference", "S00", True, ["NONSELECTIVE"] * 3)
    ]

    for identity, policy, valid, actions in specifications:

        retained = np.array(actions) != "REVIEW"

        job_rows.append({
            "job_id": identity,
            "outer_fold": 1,
            "policy": policy,
            "mode": "SYNTHETIC",
            "selection_valid": valid,
            "retained_records": int(retained.sum()),
            "actual_coverage": (
                retained.mean()
                if valid else np.nan
            )
        })

        frame = ids.copy()

        frame["job_id"] = identity
        frame["retained"] = retained.astype(int)
        frame["final_action"] = actions

        decision_frames.append(frame)

    results, sensitivity = evaluate_policies(
        supervision,
        pd.DataFrame(job_rows),
        pd.concat(decision_frames, ignore_index=True),
        taxonomy
    )

    valid = results.loc[
        results["job_id"].eq("valid")
    ].iloc[0]

    check(
        "Selective risk fixture",
        np.isclose(valid["selective_risk"], 0.25)
    )

    check(
        "Specificity fixture",
        np.isclose(valid["specificity"], 0.5)
    )

    check(
        "Correct-child recall fixture",
        np.isclose(valid["correct_child_recall"], 1 / 3)
    )

    check(
        "Review cost fixture",
        np.isclose(
            valid["overall_decision_cost"],
            1 / 3
        )
    )

    invalid = results.loc[
        results["job_id"].eq("invalid")
    ].iloc[0]

    check(
        "Infeasible risk remains undefined",
        np.isnan(invalid["selective_risk"])
    )

    check(
        "All nine loss combinations evaluated per job",
        len(sensitivity) == 27
    )

    return results, sensitivity


# ==========================================================
# Future authorized outcome execution
# ==========================================================

def execute_outcomes(
    args,
    taxonomy,
    hierarchical_loss,
    loader_module
):

    check(
        "Explicit authorization and prediction hashes supplied",
        args.authorization_sha256 is not None
        and args.prediction_manifest_sha256 is not None
    )

    check(
        "Test authorization unchanged",
        sha256(TEST_AUTH) == args.authorization_sha256
    )

    auth = read_json(TEST_AUTH)

    check(
        "Test outcome access approved",
        auth["researcher_explicit_approval"] is True
        and auth["outer_test_access_authorized"] is True
        and auth["operations"]["evaluation_targets"] is True
        and auth["permitted_roles"] == ["test"]
    )

    check(
        "Outcome evaluator bound to authorization",
        auth["outcome_runner_sha256"]
        == sha256(Path(__file__))
    )

    check(
        "Outcome contract bound to authorization",
        auth["outcome_runner_contract_sha256"]
        == sha256(OUTCOME_CONTRACT)
    )

    contract = read_json(OUTCOME_CONTRACT)

    for path, digest in contract["source_artifacts"].items():

        check(
            f"Outcome evaluator source verified: {path}",
            sha256(resolve(path)) == digest
        )

    check(
        "Prediction completion checksum verified",
        sha256(PREDICTION_MANIFEST)
        == args.prediction_manifest_sha256
    )

    manifest = read_json(PREDICTION_MANIFEST)

    check(
        "All predictions locked before outcome access",
        manifest["status"] == "OUTER_TEST_PREDICTIONS_LOCKED"
        and manifest["completed_outer_folds"] == [1, 2, 3]
        and manifest["records"] == 1726
        and manifest["outer_test_outcomes_loaded"] is False
        and manifest["authorization_sha256"]
        == args.authorization_sha256
        and manifest["runner_contract_sha256"]
        == sha256(PREDICTION_CONTRACT)
    )

    inventory = {}

    for item in manifest["exported_artifacts"]:

        path = resolve(item["path"])

        check(
            f"Locked test artifact verified: {path.name}",
            sha256(path) == item["sha256"]
        )

        inventory[path] = item["sha256"]

    check(
        "Complete locked prediction artifacts",
        len(inventory) == 18
    )

    check(
        "No previous outcome execution",
        not OUTCOME_MANIFEST.exists()
        and not list(OUTCOME_DIR.glob("test_outer_*"))
    )

    loader = loader_module.build_empirical_loader(
        "test",
        args.authorization_sha256
    )

    def find_file(filename):

        matches = [
            path for path in inventory
            if path.name == filename
        ]

        check(
            f"Unique locked test artifact: {filename}",
            len(matches) == 1
        )

        return matches[0]

    fold_inputs = {}

    # Restore all three verified prediction locks
    # before loading any outcomes.
    for fold, expected in EXPECTED_COUNTS.items():

        prefix = f"test_outer_{fold:02d}"

        prediction_path = find_file(
            f"{prefix}_predictions.csv"
        )

        stored_receipt = read_json(
            find_file(f"{prefix}_receipt.json")
        )

        receipt = loader.lock_predictions(
            fold,
            "test",
            prediction_path
        )

        check(
            f"Fold {fold}: original lock reproduced",
            receipt == stored_receipt
        )

        inputs = {
            suffix: read_csv(
                find_file(f"{prefix}_{suffix}.csv")
            )
            for suffix in [
                "predictions",
                "operational_covariates",
                "policy_jobs",
                "policy_decisions",
                "recalibrated_probabilities"
            ]
        }

        check(
            f"Fold {fold}: test prediction count",
            len(inputs["predictions"]) == expected
            and len(inputs["policy_jobs"]) == 77
            and len(inputs["policy_decisions"])
            == expected * 77
        )

        for suffix in [
            "operational_covariates",
            "recalibrated_probabilities"
        ]:

            check(
                f"Fold {fold}/{suffix}: exact alignment",
                inputs["predictions"][KEYS].equals(
                    inputs[suffix][KEYS]
                )
            )

        loader.authorize(
            fold,
            "test",
            "evaluation_targets"
        )

        fold_inputs[fold] = inputs

    check(
        "All test fold locks restored",
        len(loader.prediction_locks) == 3
    )

    OUTCOME_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    artifacts = []

    for fold, inputs in fold_inputs.items():

        targets = loader.load_targets(
            fold,
            "test"
        )

        supervision = build_supervision(
            inputs["predictions"],
            inputs["operational_covariates"],
            targets,
            taxonomy,
            hierarchical_loss
        )

        for estimator in ["E03", "E04"]:

            column = (
                f"{estimator}_recalibrated_probability"
            )

            supervision[column] = inputs[
                "recalibrated_probabilities"
            ][column].to_numpy()

        policy_results, sensitivity = evaluate_policies(
            supervision,
            inputs["policy_jobs"],
            inputs["policy_decisions"],
            taxonomy
        )

        for suffix, frame in {
            "evaluation_supervision": supervision,
            "policy_results": policy_results,
            "loss_sensitivity": sensitivity
        }.items():

            path = (
                OUTCOME_DIR /
                f"test_outer_{fold:02d}_{suffix}.csv"
            )

            save_exclusive(path, frame)

            artifacts.append({
                "path": relative(path),
                "sha256": sha256(path)
            })

        print(
            f"Outer fold {fold}: "
            f"{len(supervision)} outcomes evaluated"
        )

    for path, digest in inventory.items():

        check(
            "Original test artifact remains unchanged",
            sha256(path) == digest
        )

    with OUTCOME_MANIFEST.open(
        "x",
        encoding="utf-8"
    ) as handle:

        json.dump({
            "research_name": "DSHC",
            "status": "OUTER_TEST_OUTCOMES_EVALUATED",
            "records": 1726,
            "completed_outer_folds": [1, 2, 3],
            "prediction_manifest_sha256":
                args.prediction_manifest_sha256,
            "authorization_sha256":
                args.authorization_sha256,
            "additional_model_training_performed": False,
            "formal_hypothesis_testing_completed": False,
            "exported_artifacts": artifacts
        }, handle, indent=2)

    print("Outcome evaluation completed.")
    print("Outcome checksum:", sha256(OUTCOME_MANIFEST))


# ==========================================================
# Main
# ==========================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--execute",
        action="store_true"
    )

    parser.add_argument("--authorization-sha256")

    parser.add_argument("--prediction-manifest-sha256")

    args = parser.parse_args()

    print("=" * 72)
    print("DSHC RESEARCH")
    print("PHASE 10 | INDEPENDENT EMPIRICAL EVALUATION")
    print("02A | OUTCOME EVALUATION RUNNER")
    print("=" * 72)

    if not args.execute:

        check(
            "Outer test authorization absent",
            not TEST_AUTH.exists()
        )

        check(
            "Outer test outcomes absent",
            not OUTCOME_MANIFEST.exists()
        )

    taxonomy, hierarchical_loss, loader_module = (
        recover_protocol()
    )

    if args.execute:

        execute_outcomes(
            args,
            taxonomy,
            hierarchical_loss,
            loader_module
        )

        return

    results, sensitivity = validate_fixture(
        taxonomy,
        hierarchical_loss
    )

    results.to_csv(
        TABLES /
        "phase10_02A_synthetic_outcome_metrics.csv",
        index=False
    )

    sensitivity.to_csv(
        TABLES /
        "phase10_02A_synthetic_loss_sensitivity.csv",
        index=False
    )

    pd.DataFrame(CHECKS).to_csv(
        VALIDATED /
        "phase10_02A_outcome_validation_checks.csv",
        index=False
    )

    sources = [
        Path(__file__),
        PREDICTION_RUNNER,
        PREDICTION_CONTRACT,
        RELEASE,

        CONFIGS /
        "07_independent_association_contract.json",

        CONFIGS /
        "phase10_01_calibration_transfer_contract.json"
    ]

    contract = {
        "research_name": "DSHC",
        "phase": 10,
        "step": "02A",

        "outcome_evaluator_implemented": True,
        "synthetic_outcome_validation_completed": True,

        "all_test_predictions_locked_before_outcomes": True,

        "core_adjustment_covariates": CORE_CONTROLS,

        "primary_error_target": "child_exact_set_error",

        "primary_error_comparison": ["E03", "E04"],
        "primary_selective_comparison": ["S04", "S05"],

        "primary_coverage": 0.8,

        "backoff_costs": COSTS,
        "review_costs": COSTS,

        "primary_backoff_cost": 0.5,
        "primary_review_cost": 0.5,

        "expected_test_records": 1726,

        "statistical_analysis_runner_complete": False,
        "outer_test_access_authorized": False,
        "formal_hypothesis_testing_authorized": False,

        "source_artifacts": {
            relative(path): sha256(path)
            for path in sources
        }
    }

    OUTCOME_CONTRACT.write_text(
        json.dumps(contract, indent=2),
        encoding="utf-8"
    )

    print("\n" + "=" * 72)
    print("02A | FINAL OUTCOME EVALUATION SUMMARY")
    print("=" * 72)

    print("Hierarchical dimensions       : 49")
    print("Core H1 covariates            : 4")
    print("Synthetic outcome records     : 3")
    print("Synthetic policy profiles     :", len(results))
    print("Loss sensitivity profiles     :", len(sensitivity))
    print("Validation checks             :", len(CHECKS))
    print("Failed validation checks      : 0")

    print("\nSYNTHETIC POLICY METRICS")

    print(
        results[
            [
                "job_id",
                "selection_valid",
                "selective_risk",
                "specificity",
                "correct_child_recall",
                "overall_decision_cost"
            ]
        ].to_string(index=False)
    )

    print("\nRESEARCH STATUS")
    print("Outcome evaluator              : IMPLEMENTED")
    print("H1 supervision reconstruction  : VALIDATED")
    print("H2 exact-set error outcomes    : VALIDATED")
    print("H3 hierarchical metrics        : VALIDATED")
    print("Loss sensitivity               : VALIDATED")
    print("Statistical analysis runner    : PENDING")
    print("Outer test outcomes loaded     : NO")
    print("Outer test access              : BLOCKED")
    print("Primary hypotheses H1/H2/H3    : UNTESTED")
    print("Formal hypothesis testing      : BLOCKED")

    print("\n" + "=" * 72)
    print("02A | OUTCOME EVALUATION VALIDATION COMPLETED")
    print("=" * 72)


if __name__ == "__main__":
    main()
