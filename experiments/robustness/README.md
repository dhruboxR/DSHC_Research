
# DSHC | Ablation and Robustness Evaluation

Phase 8 investigates whether classifier weaknesses limit the effectiveness of Defect-Informed Selective Hierarchical Classification (DSHC), and whether stronger classification configurations improve automation coverage and defect-informed decision-making.

## 1. Objectives

- Investigate classification errors, label scarcity and prediction omissions.
- Evaluate class weighting and nested threshold selection.
- Reconstruct matched error and action-risk estimators.
- Compare conventional (S04) and defect-informed (S05) selective policies.
- Preserve the original research hypotheses and frozen experimental protocol.

## 2. Classifier Robustness

Four TF-IDF and logistic regression configurations were evaluated using identical development partitions.

| Model | Configuration | Child Micro-F1 | Child Macro-F1 | Maximum Coverage |
|---|---|---:|---:|---:|
| B02 | Original baseline | 0.2263 | 0.0301 | 37.93% |
| R-B01 | Class weighting | 0.3468 | 0.1093 | 61.60% |
| R-B02 | Nested threshold selection | **0.4578** | 0.1057 | **98.17%** |
| R-B03 | Weighting + nested thresholds | 0.4472 | **0.1472** | 96.97% |

Nested threshold selection substantially improved classification performance and coverage feasibility. Both R-B02 and R-B03 supported the original 80% automation target in every development fold.

## 3. Error and Action-Risk Estimation

- Trained 24 error estimators and 48 action-risk estimators.
- Exactly reproduced all six original B02 error estimators and 12 action-risk models.
- Preserved matched features, training populations and loss supervision.
- Examined the contribution of predicted non-conformance probabilities.

![Error Score Changes](outputs/figures/07A_error_score_change_robustness.png)

![Action Risk Changes](outputs/figures/08A_matched_action_risk_changes.png)

The additional defect probability produced relatively small fitted score changes. Conventional and defect-informed risk rankings remained highly correlated.

## 4. Selective Classification Results

Evaluated 240 retrospective policy configurations, including 158 feasible and 82 infeasible coverage evaluations.

### Hierarchical Risk at 80% Coverage

| Classifier | S04 | S05 | Difference (S05 − S04) |
|---|---:|---:|---:|
| B02 | Infeasible | Infeasible | N/A |
| R-B01 | Infeasible | Infeasible | N/A |
| R-B02 | 0.546416 | 0.546254 | -0.000162 |
| R-B03 | 0.565235 | 0.564790 | -0.000445 |

Lower hierarchical risk is preferable.

![Risk Coverage Curves](outputs/figures/09A_robustness_risk_coverage_curves.png)

![Paired Policy Risk Differences](outputs/figures/09A_paired_policy_risk_differences.png)

![Action Distributions](outputs/figures/09A_primary_coverage_action_distributions.png)

Defect-informed selection produced marginal risk reductions at 80% coverage for both nested-threshold configurations. However, results at common 20% coverage were mixed.

## 5. Main Findings

- Classification errors were strongly affected by label imbalance and prediction omissions.
- Threshold selection addressed much of the original automation coverage limitation.
- Class weighting improved fine-grained classification performance.
- Defect information produced limited additional changes in fitted risk estimates.
- Consistent independent improvement from defect-informed selection has not yet been established.

All downstream fitted-risk results are retrospective development diagnostics, not independent evaluation results.

## 6. Reproducibility and Validation

| Component | Result |
|---|---:|
| Development OOF slots | 2,573 |
| Traditional binary classifier fits | 3,042 |
| Error estimators | 24 |
| Action-risk estimators | 48 |
| Phase 8 manifests verified | 20 |
| Inherited artifacts verified | 300 |
| Frozen artifacts preserved | 422 |
| Technical readiness gates | 12/12 |

### Folder Structure

    robustness/
    ├── configs/       # Experimental protocols and authorizations
    ├── scripts/       # Robustness experiments and validation
    ├── models/        # Trained estimators
    └── outputs/
        ├── figures/   # Experimental visualizations
        ├── tables/    # Comparative results
        ├── metrics/   # Evaluation records
        ├── features/  # Threshold-aware feature matrices
        ├── predictions/
        ├── reports/
        └── validated/ # Verified manifests

## 7. Research Status

Phase 8 implementation and technical validation are complete. Scientific closure approval remains pending.

The original B02 classifier, D02 defect predictor, E03/E04 comparison, S04/S05 comparison and 80% coverage target remain preserved.

Formal hypothesis testing, reserved calibration access and outer test evaluation have not been performed.

The next stage will prepare independent evaluation and statistical inference.
