# DSHC | Phase 5: Defect-Error Association

**Defect-Informed Selective Hierarchical Software Requirements Classification**

## 1. Overview

This phase investigates the relationship between specification defects and hierarchical classification errors using the approved B02 classifier and frozen PROMISE++ dataset (`DSHC_v1`).

**Research Question (RQ1):** Are specification defects associated with hierarchical classification errors after accounting for requirement length, label complexity and training label scarcity?

Non-conformance is the primary specification defect, non-singularity is secondary, and ambiguity cues are exploratory.

## 2. Dataset and Experimental Design

| Property | Value |
|---|---:|
| Primary research population | 1,726 |
| Projects | 82 |
| Leakage components | 75 |
| Development outer folds | 3 |
| Development OOF slots | 2,573 |
| Classification error slots | 2,191 |
| Correct classification slots | 382 |
| Missing values | 0 |

All analyses use validated development out-of-fold predictions. Repeated development slots are not treated as independent observations.

Gold defect annotations and gold label characteristics are used exclusively for diagnostic association analysis.

## 3. Descriptive Defect-Error Associations

The observed child exact-set error risk differences were:

| Specification defect | Fold 1 | Fold 2 | Fold 3 | Mean |
|---|---:|---:|---:|---:|
| Non-conformance | +6.85 | +0.47 | +1.27 | +2.86 |
| Non-singularity | +5.72 | +8.83 | −1.14 | +4.47 |
| Ambiguity cues | +2.27 | −7.27 | −2.20 | −2.40 |

*Risk differences are expressed in percentage points.*

Non-conformance shows a consistent positive unadjusted association, although its mean magnitude falls below the prespecified practical threshold of 3 percentage points.

![Non-conformance Error Rates](outputs/figures/02_non_conformance_error_rates.png)

![Defect-Error Risk Differences](outputs/figures/02_defect_error_risk_differences.png)

![Non-conformance Contingency Tables](outputs/figures/02_non_conformance_contingency_tables.png)

![Defect Count and Classification Error](outputs/figures/02_defect_count_error_relationship.png)

## 4. Adjustment Covariate Analysis

Seven adjustment covariates were validated, covering requirement length, gold label cardinality, training label prevalence, training-absent labels and linguistic characteristics.

Non-conforming requirements showed substantial differences in modal usage and requirement length.

| Covariate | Fold 1 SMD | Fold 2 SMD | Fold 3 SMD |
|---|---:|---:|---:|
| Log word count | 0.446 | 0.468 | 0.250 |
| Gold child cardinality | 0.176 | 0.098 | 0.130 |
| Gold label training prevalence | −0.343 | −0.059 | −0.079 |
| Mandatory modal | −1.180 | −1.000 | −1.361 |
| Weak modal | 0.684 | 0.646 | 0.799 |

All 27 inspected within-fold regression designs had full matrix rank. However, this did not guarantee regression feasibility.

![Covariate Balance](outputs/figures/03_non_conformance_covariate_balance.png)

![Requirement Length Distribution](outputs/figures/03_requirement_length_by_non_conformance.png)

![Covariate Correlations](outputs/figures/03_covariate_correlation_matrices.png)

## 5. Association Models and Feasibility

| Model | Specification | Estimable |
|---|---|---:|
| A01 | Unadjusted logistic regression | 9/9 |
| A02 | Primary adjusted logistic regression | 0/9 |
| A03 | Additional linguistic adjustment | 0/9 |
| A04 | L2-regularized adjusted regression | 27/27 |
| A05 | Supported-label population regression | 3/9 |

![Association Model Feasibility](outputs/figures/08_association_model_feasibility.png)

### Structural separation

All 18 original adjusted regression attempts encountered quasi-complete separation.

| Outer fold | Training-absent gold slots | Classification errors |
|---|---:|---:|
| 1 | 20 | 20 |
| 2 | 22 | 22 |
| 3 | 6 | 6 |
| **Total** | **48** | **48** |

The classifier cannot predict categories absent from its training partition under the implemented constant-probability fallback.

Gold child-label cardinality also produces quasi-complete separation in Folds 1 and 3, even after excluding training-absent gold labels.

## 6. Separation-Aware Sensitivity Analysis

The penalized A04 model and restricted-population A05 model were investigated without modifying the primary association specification.

### Primary defect: Non-conformance

| Model | Fold 1 | Fold 2 | Fold 3 |
|---|---:|---:|---:|
| A01: Unadjusted | +6.849 | +0.471 | +1.267 |
| A02: Primary adjusted | N/A | N/A | N/A |
| A04: Penalized (C=1) | −3.234 | −1.772 | +0.753 |
| A05: Supported labels | N/A | −1.849 | N/A |

*Risk differences are expressed in percentage points. N/A indicates estimation infeasibility.*

![Unadjusted and Adjusted Associations](outputs/figures/08_non_conformance_adjustment_comparison.png)

![Regularization Sensitivity](outputs/figures/08_regularization_sensitivity.png)

The mean non-conformance risk difference changes from +2.86 percentage points under A01 to −1.42 under A04.

Adjustment with regularization reverses the association direction in two of three folds. The development evidence therefore does not consistently support the hypothesized positive adjusted association.

A04 introduces regularization dependence, while A05 changes the target population. Neither replaces the original primary analysis.

## 7. Statistical Inference Framework

A cluster-aware bootstrap implementation was developed and validated using synthetic data.

| Configuration | Specification |
|---|---|
| Bootstrap replicates | 10,000 |
| Random seed | 2026 |
| Resampling unit | Whole leakage component |
| Stratification | Outer evaluation fold |
| Ordinary confidence level | 95% |
| Multiplicity-adjusted confidence | 98.3333% |
| Minimum valid replicate fraction | 95% |
| Practical risk difference threshold | 0.03 |

Synthetic validation completed successfully for 10,000 unadjusted and 100 adjusted bootstrap replicates.

No statistical inference on actual research outcomes or formal hypothesis testing was performed.

## 8. Scientific Decisions

- Preserve A02 as the primary association model.
- Report separated regression models as infeasible.
- Retain A04 and A05 as exploratory sensitivity analyses.
- Preserve negative and inconsistent development findings.
- Maintain the original dataset, taxonomy, partitions and hypotheses.
- Continue RQ2 independently of RQ1 estimation feasibility.

## 9. Directory Structure

```text
defect_error_association/
├── README.md
├── scripts/
├── configs/
├── models/
└── outputs/
    ├── reports/
    ├── tables/
    ├── figures/
    ├── validated/
    └── metrics/
```

## 10. Final Status

| Component | Result |
|---|---|
| Planned scripts | 10/10 completed |
| Inherited artifacts verified | 368 |
| Frozen artifacts preserved | 422/422 |
| Technical readiness gates | 10/10 passed |
| Final validation checks | 89/89 passed |
| Figures generated | 10 |
| Scientific closure | Approved |
| Phase 6 implementation | Authorized |
| Primary hypothesis H1 | Untested |
| Reserved calibration access | Blocked |
| Outer test access | Blocked |

## 11. Conclusion

Phase 5 identified structural classification limitations, regression separation and inconsistent adjusted defect-error associations.

Although non-conformance shows positive unadjusted associations, the exploratory adjusted results do not consistently preserve this direction.

These findings establish important limitations for defect-informed classification reliability. They do not confirm or reject H1.

Final inference integration and full adjusted bootstrap benchmarking remain pending before confirmatory evaluation.

**Phase 5 is complete and scientifically approved.**

**Next:** Phase 6 | Defect-Informed Error Prediction (RQ2).