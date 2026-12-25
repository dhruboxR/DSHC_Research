# DSHC | Phase 9: Independent Evaluation Integration

## Overview

This phase integrates the previously developed components of
Defect-Informed Selective Hierarchical Classification (DSHC)
into a guarded independent evaluation pipeline.

The objective is to prepare a leakage-controlled evaluation
of defect-error association, incremental error prediction,
and defect-informed selective hierarchical classification.

## Research Hypotheses

| Hypothesis | Research objective |
|---|---|
| H1 | Determine whether non-conformance is associated with classification errors after adjustment. |
| H2 | Determine whether predicted defect probability improves error detection. |
| H3 | Determine whether defect-informed hierarchical decisions reduce selective risk at matched coverage. |

## Evaluation Design

The primary population contains 1,726 requirements from
82 projects, with 9 parent and 40 child categories.

Three project-disjoint and leakage-component-controlled
outer folds are preserved.

| Partition | Fold 1 | Fold 2 | Fold 3 | Total slots |
|---|---:|---:|---:|---:|
| Development | 860 | 934 | 779 | 2,573 |
| Calibration | 304 | 285 | 290 | 879 |
| Outer test | 562 | 507 | 657 | 1,726 |

Development and calibration slots can repeat across outer folds.

![Primary partition distribution](outputs/figures/12_01_primary_partition_distribution.png)

## Integrated Models

| Component | Models | Artifacts |
|---|---|---:|
| Hierarchical classification | B02 | 3 |
| Defect prediction | D02 | 3 |
| Error estimation | E00, E03, E04 | 9 |
| Action-risk estimation | AR01–AR04 | 12 |
| Total | 9 model configurations | 27 |

All original model artifacts are preserved.

![Registered model architecture](outputs/figures/12_02_registered_model_architecture.png)

## Completed Work

- Verified the provenance of all registered model artifacts.
- Integrated hierarchical classification and defect prediction.
- Reconstructed matched 155- and 156-dimensional error features.
- Integrated action-specific hierarchical loss estimation.
- Validated selective policies S00–S05 and FINE-only ablations.
- Implemented secondary probability recalibration.
- Implemented empirical threshold calibration.
- Integrated annotation and hierarchical loss sensitivity utilities.
- Validated cluster bootstrap and equal-component weighting.
- Implemented guarded partition access and prediction locking.
- Completed end-to-end synthetic inference validation.

## Validation Findings

The end-to-end synthetic pipeline correctly identified
infeasible 80% coverage budgets rather than forcing
unavailable automated actions.

![Synthetic coverage feasibility](outputs/figures/12_03_synthetic_coverage_feasibility.png)

These synthetic results validate implementation behavior.
They do not measure independent empirical performance.

## Final Readiness

| Component | Result |
|---|---:|
| Frozen artifacts verified | 422 |
| Registered model artifacts | 27 |
| Readiness gates passed | 13/13 |
| Validation checks in readiness review | 1,315 |
| Failed validation checks | 0 |
| Outstanding evaluation requirements | 8 |

![Calibration readiness](outputs/figures/12_04_calibration_readiness_validation.png)

## Primary Scientific Specifications

- Primary classifier: B02
- Primary defect predictor: D02
- Error prediction comparison: E03 versus E04
- Selective classification comparison: S04 versus S05
- Primary coverage target: 80%
- Bootstrap replicates: 10,000
- Multiplicity-adjusted confidence level: 98.333%

These specifications remain unchanged.

## Directory Structure

    independent_evaluation/
    ├── scripts/
    ├── configs/
    ├── models/
    ├── outputs/
    │   ├── figures/
    │   ├── metrics/
    │   ├── predictions/
    │   ├── reports/
    │   ├── tables/
    │   └── validated/
    └── README.md

## Research Limitations and Status

Phase 9 establishes technical readiness for staged empirical
calibration. It does not establish independent predictive
improvement, statistical support for H1–H3, or a formal
risk guarantee.

The next phase conducts empirical calibration, prepares
the final outer-test evaluator, performs hypothesis testing,
and completes outstanding sensitivity analyses.

Frozen DSHC_v1 artifacts remain unchanged.
