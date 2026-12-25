# DSHC | Phase 6: Defect-Informed Error Prediction

**Defect-Informed Selective Hierarchical Software Requirements Classification**

## Overview

Phase 6 investigates whether predicted specification defects provide additional information for predicting hierarchical software requirements classification errors.

**RQ2:** Can predicted specification defects improve classification error prediction beyond conventional uncertainty, prediction structure and linguistic features?

The primary comparison is E03 versus E04, isolating the contribution of predicted non-conformance.

## Dataset and Experimental Configuration

| Property | Value |
|---|---:|
| Dataset | PROMISE++ |
| Primary research population | 1,726 |
| Projects | 82 |
| Outer development folds | 3 |
| Development OOF slots | 2,573 |
| Unique development requirements | 1,587 |
| Classification error slots | 2,191 |
| Correct classification slots | 382 |
| Error prevalence | 85.15% |
| Primary classifier | B02 |
| Primary defect predictor | D02 |

All estimators are trained separately within each outer development fold using validated out-of-fold base-model features.

## Error Estimator Configurations

| ID | Features | Dimensions |
|---|---|---:|
| E00 | Child mean binary entropy | 1 |
| E01 | Probabilities, support masks and uncertainty | 116 |
| E02 | E01 + prediction structure | 126 |
| E03 | E02 + linguistic features | 155 |
| E04 | E03 + predicted non-conformance | 156 |
| E05 | E04 + predicted non-singularity | 157 |
| E06 | E05 + predicted ambiguity cues | 158 |
| E07 | E03 + gold non-conformance (oracle) | 156 |
| E08 | Linguistic features only | 29 |
| E09 | Predicted non-conformance only | 1 |

All models use L2-regularized logistic regression with C=1.0, LBFGS, StandardScaler, a maximum of 2,000 iterations and random seed 42. Hyperparameter tuning and class weighting are disabled.

E07 is restricted to oracle diagnostics and excluded from operational selection.

## Traditional Error Estimators

Nine traditional uncertainty-based estimators were trained successfully across three outer folds.

![Traditional Fitted Score Distributions](outputs/figures/03_traditional_fitted_score_distributions.png)

![Traditional Estimator Training Cost](outputs/figures/03_traditional_estimator_training_cost.png)

## Primary Defect-Informed Comparison

Six matched E03 and E04 models were trained using identical supervision, shared features and scaling configurations.

| Diagnostic | Fold 1 | Fold 2 | Fold 3 |
|---|---:|---:|---:|
| E04 defect coefficient | -0.12683 | +0.73543 | -0.03349 |
| Mean absolute score change | 0.00226 | 0.00598 | 0.00032 |
| Pearson correlation | 0.99985 | 0.99814 | 0.99999 |
| Spearman correlation | 0.99944 | 0.99008 | 0.99991 |
| Ranking overlap at 80% | 99.71% | 97.33% | 99.84% |

Predicted non-conformance produces inconsistent coefficient directions and relatively small changes in fitted error probabilities.

![Predicted Defect Coefficients](outputs/figures/04_predicted_defect_coefficients.png)

![Primary Fitted Score Distributions](outputs/figures/04_primary_fitted_score_distributions.png)

![Matched Fitted Score Comparison](outputs/figures/04_matched_fitted_score_comparison.png)

## Secondary Defect-Informed Estimators

E05 incorporates predicted non-singularity, while E06 additionally incorporates predicted ambiguity cues.

| E06 defect coefficient | Fold 1 | Fold 2 | Fold 3 |
|---|---:|---:|---:|
| Non-conformance | -0.27611 | +0.80762 | -0.16083 |
| Non-singularity | -0.00582 | -0.36759 | +0.60857 |
| Ambiguity cues | -0.66675 | +0.18774 | -0.08885 |

All five secondary defect-model coefficient combinations exhibit sign reversals across folds.

![Secondary Defect Coefficients](outputs/figures/05_secondary_defect_coefficients.png)

![Secondary Fitted Score Distributions](outputs/figures/05_secondary_fitted_score_distributions.png)

## Oracle and Standalone Estimators

| Estimator | Fold 1 | Fold 2 | Fold 3 |
|---|---:|---:|---:|
| E07: Gold non-conformance with controls | -0.21162 | -0.01841 | -0.91717 |
| E09: Predicted non-conformance only | +0.26983 | +0.00557 | +0.14145 |

E07 exhibits consistently negative defect coefficients, whereas E09 exhibits consistently positive coefficients.

These configurations contain different adjustment features. Their coefficient differences cannot be attributed solely to gold versus predicted defect annotations.

![Standalone Score Distributions](outputs/figures/06_standalone_fitted_score_distributions.png)

![Oracle and Standalone Defect Coefficients](outputs/figures/06_oracle_standalone_defect_coefficients.png)

## Score Distribution and Ranking Diagnostics

A total of 25,730 fitted diagnostic scores and 3,165 coefficient profiles were inspected.

![Operational Score Concentration](outputs/figures/07_operational_score_concentration.png)

![High Error Score Concentration](outputs/figures/07_high_score_concentration.png)

![Primary Ranking Overlap](outputs/figures/07_primary_ranking_overlap.png)

The high E03/E04 ranking agreement suggests that predicted non-conformance provides limited changes to fitted rankings. Independent predictive improvement remains unestablished.

## Reproducibility and Integration

| Component | Result |
|---|---:|
| Trained estimators | 30 |
| Operational models | 27 |
| Isolated oracle models | 3 |
| Reproduced diagnostic scores | 25,730 |
| Maximum reproduction difference | 0.000 |
| Coefficient stability profiles | 1,055 |
| Figures | 12 |
| Inherited artifacts verified | 512 |
| Frozen artifacts preserved | 422 |
| Technical readiness gates | 10/10 |
| Final validation checks | 222/222 |

## Methodological Limitations

- Fitted meta-estimator scores are in-sample training diagnostics.
- Independent AP, AUROC, Brier score and calibration have not been evaluated.
- Repeated development slots cannot be treated as independent observations.
- Naive meta-level cross-validation is prohibited.
- OOF versus final-refit feature distribution differences require investigation.
- Gold defect annotations remain excluded from operational prediction.
- Final numerical and statistical inference reconciliation remains pending.

## Directory Structure

```text
error_prediction/
├── README.md
├── scripts/
├── configs/
├── models/
│   ├── E00-E06, E08-E09/
│   └── oracle_only/
├── logs/
└── outputs/
    ├── reports/
    ├── tables/
    ├── figures/
    ├── validated/
    ├── predictions/
    └── metrics/
```

## Final Status

| Component | Status |
|---|---|
| Phase 6 technical implementation | Completed |
| Primary E03/E04 comparison | Preserved |
| Primary hypothesis H2 | Untested |
| Negative and inconsistent findings | Preserved |
| Oracle isolation | Validated |
| Independent evaluation | Pending |
| Scientific closure | Pending researcher approval |
| Reserved calibration access | Blocked |
| Outer test access | Blocked |

## Conclusion

Phase 6 successfully implements all ten registered error estimator configurations and verifies reproducibility across three outer development folds.

Development diagnostics reveal inconsistent defect coefficient directions and high agreement between conventional and defect-informed fitted scores.

These observations do not establish incremental predictive effectiveness and do not confirm or reject H2.

**Next: Phase 7 | Selective Hierarchical Classification (RQ3).**