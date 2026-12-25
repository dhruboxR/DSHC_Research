# DSHC Research | Dataset Preparation

![Phase](https://img.shields.io/badge/Phase-03-blue)
![Status](https://img.shields.io/badge/Status-Completed-success)
![Dataset](https://img.shields.io/badge/Dataset-PROMISE%2B%2B-orange)
![Release](https://img.shields.io/badge/Release-DSHC_v1-purple)

## 1. Overview

This phase prepares the PROMISE++ dataset for **Defect-Informed Selective Hierarchical Classification (DSHC)**.

The objective is to construct a reliable, reproducible and leakage-controlled experimental framework for investigating the relationship between specification quality defects and hierarchical software requirements classification errors across unseen projects.

## 2. Preparation Pipeline

| Script | Description |
|---|---|
| 00 | Workspace initialization and source validation |
| 01 | Annotation semantics and version analysis |
| 02 | Research population construction |
| 03 | Hierarchical taxonomy and target encoding |
| 04 | Duplicate and annotation conflict handling |
| 05 | Leakage-controlled outer partition construction |
| 06 | Nested validation and cross-fitting |
| 07 | Baseline models and control feature specification |
| 08 | Evaluation metrics and hierarchical loss |
| 09 | Statistical evaluation protocol |
| 10 | Experimental hypotheses and decision gates |
| 11 | Final protocol validation |
| 11A | Statistical and selective policy corrections |
| 11B | Annotation evidence and version-policy review |
| 11C | Scientific approval and dataset freeze |

## 3. Final Dataset Profile

| Property | Result |
|---|---:|
| Original corpus | 3,650 |
| Primary research requirements | 1,726 |
| Primary projects | 82 |
| Leakage components | 75 |
| Parent categories | 9 |
| Documented child categories | 40 |
| Observed child categories | 39 |
| Multilabel requirements | 185 |
| Alternative defect population | 3,281 |
| Pilot-inclusive population | 1,861 |

The primary population consists of non-pilot product-quality requirements. All documented taxonomy dimensions are retained, including the unsupported `SF.SIN` category.

### Hierarchical Taxonomy

![Hierarchical taxonomy](outputs/figures/03_hierarchical_taxonomy_incidence.png)

The taxonomy contains nine parent characteristics and forty child categories. All gold parent-child relationships passed consistency validation.

### Parent and Child Label Distribution

![Parent label distribution](outputs/figures/03_primary_parent_target_support.png)

![Child label distribution](outputs/figures/03_primary_child_target_support.png)

The distributions demonstrate substantial class imbalance. Rare and training-absent categories are retained to ensure realistic evaluation across unseen projects.

## 4. Specification Quality Defects

The numerical annotation mappings were verified using original manuscript and supplementary documentation.

| Defect | Encoding | Positive | Negative | Prevalence |
|---|---|---:|---:|---:|
| Non-conformance | `isConforming = 0` | 1,138 | 588 | 65.93% |
| Non-singularity | `isAtomic = 0` | 687 | 1,039 | 39.80% |
| Ambiguity cues | `isAmbiguous = 1` | 1,171 | 555 | 67.84% |

![Specification defect distribution](outputs/figures/03_primary_provisional_defect_support.png)

Non-conformance is selected as the primary defect variable. Non-singularity remains secondary due to substantial historical annotation revisions, while ambiguity cue prediction remains exploratory.

## 5. Leakage-Controlled Experimental Design

Normalized duplicates, detected near-duplicates, project membership and original benchmark leakage groups were considered during partition construction.

| Outer fold | Development | Calibration | Test |
|---|---:|---:|---:|
| Fold 1 | 860 | 304 | 562 |
| Fold 2 | 934 | 285 | 507 |
| Fold 3 | 779 | 290 | 657 |

![Outer partition distribution](outputs/figures/05_primary_partition_sizes.png)

![Leakage component distribution](outputs/figures/05_primary_partition_components.png)

![Child category test support](outputs/figures/05_child_label_test_support.png)

The final experimental design includes:

- Three leakage-controlled outer folds.
- Three development cross-fitting folds.
- Three nested hyperparameter tuning folds.
- Separate reserved calibration populations.
- 45 validated nested partition designs.
- 2,573 out-of-fold prediction slots.
- Zero detected partition leakage violations.

Every primary requirement appears exactly once in the outer test partitions.

## 6. Experimental Protocol

The preparation phase specifies traditional machine learning and transformer baselines, 29 linguistic control features, 10 error-estimator variants and four action-specific risk estimators.

| Research objective | Primary evaluation |
|---|---|
| Hierarchical classification | Child micro-F1 |
| Defect-error association | Adjusted marginal risk difference |
| Incremental defect information | E04 vs E03 average precision |
| Selective hierarchical prediction | S05 vs S04 risk at 80% coverage |

The statistical protocol uses paired leakage-component bootstrap resampling with 10,000 proposed replicates. Gold defect annotations are restricted to supervision, evaluation and explicitly identified diagnostic analyses.

## 7. Final Validation Results

| Validation component | Result |
|---|---:|
| Planned preparation scripts | 12/12 |
| Corrective scripts | 3/3 |
| Evaluation and policy validation tests | 99/99 |
| Corrective integration tests | 39/39 |
| Final scientific validation checks | 91/91 |
| Scientific approval requirements | 13/13 |
| Verified inherited artifacts | 408 |
| Frozen artifacts | 422 |
| Source records removed | 0 |
| Labels modified | 0 |

**Final status: Dataset preparation completed and scientific protocol approved.**

## 8. Directory Structure

```text
preparation/
├── README.md
├── scripts/
└── outputs/
    ├── figures/
    ├── reports/
    ├── tables/
    ├── validated/
    ├── splits/
    └── frozen/
        └── DSHC_v1/
```

The `DSHC_v1` release preserves 422 checksum-controlled artifacts, including the dataset, taxonomy, encoded targets, partition assignments, experimental policies and evaluation modules.

## 9. Limitations

- Historical annotation revisions and the unmatched codebook checksum remain documented provenance limitations.
- Rare categories restrict fine-grained statistical evaluation.
- The research population represents a conditional product-quality classification task.
- External generalization and formal risk-control guarantees have not been established.

## 10. Conclusion

The dataset preparation phase successfully established a validated and reproducible experimental foundation for DSHC research. All annotation encodings, population definitions, partition boundaries and experimental policies have been reviewed and approved.

The frozen release is authorized for Phase 4 baseline implementation and development-only validation. No empirical models have been trained, and the effectiveness of the proposed DSHC method remains to be evaluated.

**Next Phase:** Baseline Implementation and Experimental Pipeline Development.
