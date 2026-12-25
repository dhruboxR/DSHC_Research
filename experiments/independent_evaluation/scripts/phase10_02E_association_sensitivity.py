from pathlib import Path
import argparse
import hashlib
import importlib.util
import json

import numpy as np
import pandas as pd


WORK = Path("experiments/independent_evaluation")
SCRIPTS = WORK / "scripts"
CONFIGS = WORK / "configs"
TABLES = WORK / "outputs/tables"

ASSOCIATION = Path("experiments/defect_error_association")

CONTRACT = CONFIGS / "phase10_02E_association_sensitivity_contract.json"
APPROVAL = CONFIGS / "phase10_02E_exploratory_scope_approval.json"
AUTHORIZATION = CONFIGS / "11_test_execution_authorization.json"

CORE = [
    "log_word_count",
    "gold_child_cardinality",
    "mean_gold_label_training_prevalence",
    "any_training_absent_gold_label"
]

EXTENDED = CORE + [
    "contains_mandatory_modal",
    "contains_weak_modal",
    "contains_and"
]

EXPOSURE = "non_conformance"
OUTCOME = "child_exact_set_error"
C_GRID = [0.1, 1.0, 10.0]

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

    return json.loads(Path(path).read_text())


def save_json(path, data):

    path.parent.mkdir(parents=True, exist_ok=True)

    content = json.dumps(
        data, indent=2, sort_keys=True
    ) + "\n"

    if path.exists():

        if path.read_text() != content:
            raise RuntimeError(
                f"Existing registered artifact differs: {path}"
            )

        return

    with path.open("x") as handle:
        handle.write(content)


def load_module(name, path):

    spec = importlib.util.spec_from_file_location(
        name, path
    )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def recover_sources():

    original_contract = (
        CONFIGS / "07_independent_association_contract.json"
    )

    original = read_json(original_contract)

    check(
        "Original primary specification preserved",
        original["primary_model"] == "A02"
        and original["primary_exposure"] == EXPOSURE
        and original["primary_outcome"] == OUTCOME
        and original["core_adjustment_covariates"] == CORE
        and original["extended_adjustment_covariates"] == EXTENDED
        and original["A04_C_grid"] == C_GRID
        and original["primary_model_penalized"] is False
    )

    separation_contract = (
        ASSOCIATION / "configs/"
        "07_separation_sensitivity_contract.json"
    )

    separation = read_json(separation_contract)

    check(
        "Original penalized configuration preserved",
        separation["A04"]["sensitivity_C"] == C_GRID
        and separation["A04"]["hyperparameter_selection"] is False
        and separation["primary_model_changed"] is False
        and separation["primary_hypothesis_changed"] is False
    )

    sources = [
        SCRIPTS / "phase10_02B_statistical_inference.py",
        CONFIGS / "phase10_02B_statistical_inference_contract.json",
        CONFIGS / "phase10_02D_sensitivity_evaluation_contract.json",
        original_contract,
        separation_contract,
        ASSOCIATION / "scripts/dshc_adjusted_association.py",
        ASSOCIATION / "scripts/dshc_unadjusted_association.py",
        ASSOCIATION / "scripts/dshc_sensitivity_association.py"
    ]

    for path in sources:

        check(f"Source available: {path}", path.is_file())

        expected = original["source_artifacts"].get(str(path))

        if expected is not None:

            check(
                f"Original source checksum: {path}",
                sha256(path) == expected
            )

    primary = load_module(
        "phase10_primary", sources[0]
    )

    adjusted = load_module(
        "original_adjusted", sources[5]
    )

    unadjusted = load_module(
        "original_unadjusted", sources[6]
    )

    penalized = load_module(
        "original_penalized", sources[7]
    )

    return primary, adjusted, unadjusted, penalized, sources


def evaluate(frame, adjusted, unadjusted, penalized):

    required = [
        EXPOSURE, OUTCOME, "outer_fold"
    ] + EXTENDED

    check(
        "Complete association input schema",
        set(required) <= set(frame.columns)
    )

    results = []

    populations = [
        ("POOLED", frame, True)
    ]

    for fold in [1, 2, 3]:

        population = frame.loc[
            frame["outer_fold"].astype(int).eq(fold)
        ].copy()

        check(
            f"Fold {fold}: nonempty population",
            len(population) > 0
        )

        populations.append(
            (f"FOLD_{fold}", population, False)
        )

    for scope, sample, fold_indicators in populations:

        a01 = unadjusted.fit_unadjusted(
            sample[EXPOSURE].to_numpy(),
            sample[OUTCOME].to_numpy()
        )

        a03 = adjusted.fit_adjusted(
            sample,
            EXPOSURE,
            OUTCOME,
            EXTENDED,
            fold_indicators=fold_indicators
        )

        jobs = [
            ("A01", np.nan, a01),
            ("A03", np.nan, a03)
        ]

        for C in C_GRID:

            result = penalized.fit_penalized(
                sample,
                EXPOSURE,
                OUTCOME,
                CORE,
                C=C,
                fold_indicators=fold_indicators
            )

            jobs.append(("A04", C, result))

        for model, C, result in jobs:

            check(
                f"{scope}/{model}/{C}: result schema",
                isinstance(result, dict)
                and "risk_difference" in result
            )

            rd = result["risk_difference"]

            check(
                f"{scope}/{model}/{C}: risk difference range",
                pd.isna(rd) or -1 <= rd <= 1
            )

            results.append({
                **result,
                "scope": scope,
                "model": model,
                "C": C,
                "records": len(sample),
                "role": "SECONDARY_EXPLORATORY"
            })

    return pd.DataFrame(results)


def validate_separation(
    frame, adjusted, penalized
):

    separated = frame.copy()
    separated[OUTCOME] = separated[EXPOSURE]

    original = adjusted.fit_adjusted(
        separated,
        EXPOSURE,
        OUTCOME,
        CORE,
        fold_indicators=True
    )

    check(
        "Unpenalized separated estimate remains undefined",
        original["status"] != "ESTIMABLE"
        and pd.isna(original["risk_difference"])
    )

    for C in C_GRID:

        result = penalized.fit_penalized(
            separated,
            EXPOSURE,
            OUTCOME,
            CORE,
            C=C,
            fold_indicators=True
        )

        check(
            f"Penalized separation sensitivity C={C}",
            result["status"] == "ESTIMABLE"
            and np.isfinite(result["risk_difference"])
        )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--approve-scope", action="store_true")
    parser.add_argument("--authorization-sha256")
    parser.add_argument("--outcome-manifest-sha256")

    args = parser.parse_args()

    if args.execute and args.approve_scope:
        parser.error("Use approval and execution separately")

    print("=" * 72)
    print("DSHC RESEARCH")
    print("PHASE 10 | INDEPENDENT EMPIRICAL EVALUATION")
    print("02E | ASSOCIATION SENSITIVITY INTEGRATION")
    print("=" * 72)

    primary, adjusted, unadjusted, penalized, sources = (
        recover_sources()
    )

    TABLES.mkdir(parents=True, exist_ok=True)

    if args.execute:

        check(
            "Explicit empirical authorization provided",
            bool(args.authorization_sha256)
            and bool(args.outcome_manifest_sha256)
        )

        check(
            "Authorization checksum verified",
            sha256(AUTHORIZATION)
            == args.authorization_sha256
        )

        auth = read_json(AUTHORIZATION)

        check(
            "Association sensitivity authorization verified",
            auth.get("association_sensitivity_runner_sha256")
            == sha256(Path(__file__))
            and auth.get("association_sensitivity_runner_contract_sha256")
            == sha256(CONTRACT)
        )

        registered = read_json(CONTRACT)

        for path, digest in registered["source_artifacts"].items():

            check(
                f"Registered source verified: {path}",
                sha256(path) == digest
            )

        check(
            "Exploratory scope approval exists",
            APPROVAL.is_file()
        )

        approval = read_json(APPROVAL)

        check(
            "Exploratory scope approval verified",
            approval["approved"] is True
            and approval["contract_sha256"] == sha256(CONTRACT)
        )

        frame, _ = primary.recover_empirical_frame(args)

        check(
            "Complete held-out evaluation population",
            len(frame) == 1726
        )

        mode = "EMPIRICAL"

    else:

        check(
            "Outer test authorization absent",
            not AUTHORIZATION.exists()
        )

        frame = primary.synthetic_fixture().copy()

        rng = np.random.default_rng(2026)

        for column in EXTENDED[len(CORE):]:

            if column not in frame.columns:

                frame[column] = rng.binomial(
                    1, 0.5, len(frame)
                )

        validate_separation(
            frame, adjusted, penalized
        )

        mode = "SYNTHETIC"

    results = evaluate(
        frame, adjusted, unadjusted, penalized
    )

    check(
        "Expected association profiles",
        len(results) == 20
    )

    check(
        "Primary A02 excluded from exploratory replacement",
        "A02" not in results["model"].values
    )

    prefix = f"phase10_02E_{mode.lower()}"

    result_path = TABLES / f"{prefix}_association_results.csv"

    if args.execute and result_path.exists():

        raise RuntimeError(
            "Empirical sensitivity results already exist"
        )

    results.to_csv(result_path, index=False)

    if not args.execute:

        contract = {
            "research_name": "DSHC",
            "primary_hypothesis": "H1",
            "primary_model": "A02",
            "primary_model_changed": False,
            "primary_estimator_penalized": False,
            "secondary_models": ["A01", "A03", "A04"],
            "A04_C_grid": C_GRID,
            "A04_role": "EXPLORATORY_ONLY",
            "A04_hyperparameter_selection": False,
            "A05_integration": "PHASE10_02D",
            "evaluation_scopes": [
                "POOLED", "FOLD_1", "FOLD_2", "FOLD_3"
            ],
            "secondary_inference": "POINT_ESTIMATES_ONLY",
            "deferred_extensions": {
                "SA05": "Pilot-inclusive population",
                "SA09": "Alternative defect training population",
                "SA11": "Additional training seeds",
                "SA12": "Alternative defect variables"
            },
            "synthetic_validation_completed": True,
            "empirical_evaluation_authorized": False,
            "source_artifacts": {
                str(path): sha256(path)
                for path in sources
                + [SCRIPTS / Path(__file__).name]
            }
        }

        save_json(CONTRACT, contract)

        if args.approve_scope:

            save_json(APPROVAL, {
                "research_name": "DSHC",
                "approved": True,
                "contract_sha256": sha256(CONTRACT),
                "A04_exploratory_evaluation_approved": True,
                "deferred_extensions_accepted": [
                    "SA05", "SA09", "SA11", "SA12"
                ],
                "deferred_extensions_completed": False,
                "primary_model_changed": False,
                "outer_test_access_authorized": False,
                "additional_model_training_authorized": False
            })

    pd.DataFrame(CHECKS).to_csv(
        TABLES / f"{prefix}_validation_checks.csv",
        index=False
    )

    print("\n" + "=" * 72)
    print("02E | FINAL ASSOCIATION SENSITIVITY SUMMARY")
    print("=" * 72)

    print(f"Evaluation mode              : {mode}")
    print(f"Evaluation records           : {len(frame)}")
    print(f"Association profiles         : {len(results)}")
    print(f"Regularization candidates    : {len(C_GRID)}")
    print(f"Deferred sensitivity studies : 4")
    print(f"Validation checks            : {len(CHECKS)}")
    print("Failed validation checks     : 0")

    print("\nPOOLED ASSOCIATION SENSITIVITY")

    columns = [
        "model", "C", "records",
        "status", "risk_difference"
    ]

    print(
        results.loc[
            results["scope"].eq("POOLED")
        ][columns].to_string(index=False)
    )

    approved = (
        APPROVAL.exists()
        and read_json(APPROVAL).get("approved") is True
        and read_json(APPROVAL).get("contract_sha256")
        == sha256(CONTRACT)
    )

    print("\nRESEARCH STATUS")
    print("Original association utilities : REUSED")
    print("Primary A02 specification      : PRESERVED")
    print("A01/A03 secondary analyses     : INTEGRATED")
    print("A04 penalized sensitivity      : INTEGRATED")
    print("A05 supported-label analysis    : INTEGRATED IN 02D")

    print(
        "Exploratory scope approval      : "
        + ("APPROVED" if approved else "PENDING APPROVAL")
    )

    print("Training-dependent extensions   : DEFERRED" if approved
          else "Training-dependent extensions   : PENDING DECISION")

    print("Additional predictive training  : NO")

    if not args.execute:

        print("Outer test access               : BLOCKED")
        print("Primary hypotheses H1/H2/H3     : UNTESTED")
        print("Formal hypothesis testing       : BLOCKED")

    print("\n" + "=" * 72)
    print("02E | ASSOCIATION SENSITIVITY INTEGRATION COMPLETED")
    print("=" * 72)


if __name__ == "__main__":
    main()
