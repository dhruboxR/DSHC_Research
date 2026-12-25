# DSHC | Phase 7: Selective Hierarchical Classification

**Defect-Informed Selective Hierarchical Software Requirements Classification**

## Overview

Phase 7 investigates whether predicted specification defects improve selective hierarchical classification through action-specific risk estimation.

**RQ3:** Can defect-informed selective hierarchical classification reduce prediction risk while preserving coverage and prediction specificity?

The primary comparison is S04 versus S05 under a registered automated coverage target of 80%.

## Experimental Configuration

| Property | Value |
|---|---:|
| Dataset | PROMISE++ |
| Primary population | 1,726 requirements |
| Projects | 82 |
| Development OOF slots | 2,573 |
| Outer folds | 3 |
| Parent categories | 9 |
| Child categories | 40 |
| Primary classifier | B02 |
| Primary defect predictor | D02 |
| Primary coverage target | 80% |
| Practical risk reduction threshold | 0.02 |

## Selective Classification Framework

Three prediction actions are available:

- **FINE:** Return predicted child categories and nonredundant parent categories.
- **PARENT:** Return broader parent-level categories.
- **REVIEW:** Defer the requirement for manual review.

Action-specific risk estimators predict the expected hierarchical loss of each eligible action.

| Model | Features | Action | Dimensions |
|---|---|---|---:|
| AR01 | E03 | FINE | 155 |
| AR02 | E03 | PARENT | 155 |
| AR03 | E04 | FINE | 156 |
| AR04 | E04 | PARENT | 156 |

S04 uses AR01 and AR02. S05 uses AR03 and AR04.

E04 extends E03 with predicted non-conformance probability.

All action-risk models use Ridge regression with alpha=1.0, StandardScaler, eligible-only training and prediction clipping to [0,1].

## 1. Candidate Availability and Coverage Feasibility

| Fold | Records | FINE eligible | PARENT eligible | Maximum coverage |
|---|---:|---:|---:|---:|
| 1 | 860 | 259 | 396 | 46.05% |
| 2 | 934 | 192 | 370 | 39.61% |
| 3 | 779 | 101 | 210 | 26.96% |
| Total | 2,573 | 552 | 976 | 37.93% |

Key findings:

- Maximum fine-grained coverage: 21.45%.
- Maximum automated coverage: 37.93%.
- Parent-only eligible slots: 424.
- Mandatory review slots: 1,597.
- Common automated coverage ceiling: 26.96%.
- Primary coverage shortfall: 1,084 slots.
- Feasible development folds at 80% coverage: 0/3.

All six action-specific training populations satisfy the registered minimum support requirements.

![Maximum Coverage Feasibility](outputs/figures/02_maximum_coverage_feasibility.png)

![Action Eligibility Distribution](outputs/figures/02_action_eligibility_distribution.png)

![Coverage Budget Feasibility](outputs/figures/02_coverage_budget_feasibility_matrix.png)

![Action Training Support](outputs/figures/02_action_training_support.png)

## 2. Hierarchical Loss and Action Supervision

The frozen omission-aware hierarchical loss utility was reconciled against an independent reference implementation.

The primary parent backoff cost is 0.5, with sensitivity costs of 0.25 and 0.75.

| Fold | Mean FINE loss | Mean PARENT loss |
|---|---:|---:|
| 1 | 0.32754 | 0.63748 |
| 2 | 0.23958 | 0.60248 |
| 3 | 0.30198 | 0.65238 |

These means describe different eligible populations.

Among the 552 matched slots where both actions are eligible:

| Hindsight preference | Records | Percentage |
|---|---:|---:|
| FINE lower loss | 400 | 72.46% |
| PARENT lower loss | 48 | 8.70% |
| Equal loss | 104 | 18.84% |

Parent backoff can reduce realized loss for some requirements, but indiscriminate backoff would sacrifice useful fine-grained predictions.

![Action Loss Distributions](outputs/figures/03_action_loss_distributions.png)

![Matched Action Loss Comparison](outputs/figures/03_matched_action_loss_comparison.png)

![Hindsight Action Preferences](outputs/figures/03_hindsight_action_preferences.png)

![Backoff Cost Sensitivity](outputs/figures/03_backoff_cost_sensitivity.png)

## 3. Conventional Action-Risk Estimation

Six conventional Ridge models were trained across three outer development folds.

AR01 uses 552 eligible FINE targets. AR02 uses 976 eligible PARENT targets.

All models passed scaling, serialization and numerical reproduction checks.

![Conventional Fitted Risk Distributions](outputs/figures/05_conventional_fitted_action_risk_distributions.png)

![Conventional Risk Clipping](outputs/figures/05_conventional_action_risk_clipping.png)

## 4. Defect-Informed Action-Risk Estimation

Six additional Ridge models were trained using E04 under matched training conditions.

| Fold | FINE defect coefficient | PARENT defect coefficient |
|---|---:|---:|
| 1 | -0.016241 | -0.008590 |
| 2 | +0.154078 | -0.006079 |
| 3 | +0.021304 | -0.034643 |

FINE coefficients exhibit inconsistent directions. PARENT coefficients remain negative across all three folds.

Five of six matched comparisons produce mean absolute fitted risk differences below 0.015.

![Defect Coefficients](outputs/figures/06_action_risk_defect_coefficients.png)

![Matched Risk Differences](outputs/figures/06_matched_action_risk_differences.png)

![Matched Risk Scatterplots](outputs/figures/06_matched_action_risk_scatterplots.png)

## 5. Selective Policy Implementation

S04 and S05 follow identical decision rules:

- Select the eligible action with minimum estimated risk.
- Prefer FINE when action risks are equal.
- Rank eligible requirements by increasing estimated risk.
- Resolve ranking ties using requirement IDs.
- Apply the registered within-fold coverage budget.
- Report undefined risk when coverage is infeasible.

The implementation passed 200 randomized synthetic cases and 1,600 paired synthetic comparisons.

![Synthetic Risk-Coverage Curve](outputs/figures/07_synthetic_risk_coverage_curve.png)

![Synthetic Action Allocation](outputs/figures/07_synthetic_action_allocation.png)

These figures demonstrate policy behavior using synthetic data only.

## 6. Integrated Model Diagnostics

| Model | Eligible fitted scores | Clipping rate |
|---|---:|---:|
| AR01 | 552 | 19.02% |
| AR02 | 976 | 0.82% |
| AR03 | 552 | 18.84% |
| AR04 | 976 | 0.82% |

Matched fitted ranking overlap ranges from 97.40% to 99.68% at 80% of eligible action-specific populations.

This subset-based diagnostic is distinct from the primary 80% automated coverage target.

![Integrated Risk Clipping](outputs/figures/08_integrated_action_risk_clipping.png)

![Matched Ranking Overlap](outputs/figures/08_matched_action_risk_ranking_overlap.png)

![Defect Coefficient Stability](outputs/figures/08_defect_coefficient_stability.png)

## 7. Validation and Reproducibility

| Component | Result |
|---|---:|
| Planned scripts | 10/10 |
| Corrective scripts | 1/1 |
| Action-risk models | 12/12 |
| Eligible reproduced scores | 3,056 |
| Maximum reproduction difference | 0.000 |
| Coefficient profiles | 1,866 |
| Coefficient stability profiles | 622 |
| Generated figures | 18 |
| Inherited artifacts verified | 639 |
| Frozen artifacts preserved | 422 |
| Technical readiness gates | 10/10 |
| Final validation checks | 1,240/1,240 |

Script 04A corrected 424 ineligible FINE candidate representations without changing eligible candidates, eligibility masks or loss supervision.

## 8. Main Findings

1. Candidate availability severely restricts automated coverage under B02.
2. The registered 80% coverage target is infeasible in every development fold.
3. Parent backoff increases potential coverage by 16.48 percentage points.
4. FINE produces lower realized loss for most matched eligible requirements.
5. Predicted non-conformance produces limited changes in fitted action-risk rankings.
6. Independent selective classification improvement remains unestablished.

## 9. Methodological Limitations

- Action-risk fitted scores are in-sample diagnostics.
- Repeated development slots are not independent observations.
- The custom hierarchical loss has not established formal metric properties.
- Minimum training support thresholds have not been empirically validated.
- Independent calibration and OOF versus final-refit distribution assessment remain pending.
- Secondary policies, common-range AURC and statistical inference require further integration.
- Fourteen methodological requirements remain outstanding.

## Final Status

| Component | Status |
|---|---|
| Phase 7 primary implementation | Completed |
| Scientific closure | Approved |
| Primary S04/S05 comparison | Preserved |
| Primary coverage target | 80% preserved |
| H1, H2 and H3 | Untested |
| Negative findings | Preserved |
| Independent evaluation | Pending |
| Phase 8 planning | Authorized |
| Phase 8 empirical training | Blocked |
| Reserved calibration access | Blocked |
| Outer test access | Blocked |

## Conclusion

Phase 7 establishes a reproducible development implementation of defect-informed selective hierarchical classification.

The results reveal substantial candidate availability limitations and high fitted agreement between conventional and defect-informed action-risk estimators.

Independent evaluation is required before drawing conclusions about predictive effectiveness.

**Next: Phase 8 | Ablation and Robustness Evaluation.**