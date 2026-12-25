# DSHC | Phase 4: Baseline Implementation

**Defect-Informed Selective Hierarchical Software Requirements Classification**

## 1. Overview

This phase establishes the classification and specification defect prediction baselines required for DSHC research. It investigates model feasibility, classification reliability, prediction uncertainty and the availability of operational features for defect-informed error prediction.

The objective is to establish a reproducible experimental foundation before evaluating the proposed research method.

## 2. Dataset and Experimental Design

The experiments use the frozen PROMISE++ research dataset (`DSHC_v1`).

| Property | Value |
|---|---:|
| Original dataset records | 3,650 |
| Primary research population | 1,726 |
| Primary population projects | 82 |
| Leakage components | 75 |
| Parent categories | 9 |
| Child categories | 40 |
| Outer folds | 3 |
| Development OOF prediction slots | 2,573 |

Project-disjoint and leakage-component-aware partitioning, nested hyperparameter selection and training-only preprocessing were maintained throughout the experiments.

## 3. Implemented Baselines

| ID | Model | Purpose |
|---|---|---|
| B01 | Label prevalence | Classification reference |
| B02 | TF-IDF + Logistic Regression | Hierarchical classification |
| B03 | DistilBERT | Transformer classification pilot |
| B03-W1 | Square-root weighted DistilBERT | Imbalance investigation |
| B03-W2 | Inverse-frequency weighted DistilBERT | Imbalance investigation |
| D00 | Defect prevalence | Defect prediction reference |
| D01 | Linguistic features + Logistic Regression | Defect prediction |
| D02 | TF-IDF + Logistic Regression | Defect prediction |

## 4. Classification Results

Mean performance across the three outer development OOF folds:

| Metric | B01 | B02 |
|---|---:|---:|
| Parent micro-F1 | 0.1878 | **0.4074** |
| Child micro-F1 | 0.0000 | **0.2263** |
| Child macro-F1 | 0.0000 | **0.0301** |
| Child exact-set error | 100.00% | **85.37%** |
| Empty child predictions | 100.00% | **78.79%** |

B02 improves classification performance over the prevalence baseline. However, substantial label omission and low minority-category performance remain unresolved.

![Classification Performance](outputs/figures/06_classification_baseline_child_micro_f1.png)

![Empty Child Predictions](outputs/figures/06_classification_empty_child_predictions.png)

## 5. Specification Defect Prediction

Mean development average precision:

| Specification defect | D00 | D01 | D02 |
|---|---:|---:|---:|
| Non-conformance | 0.6320 | 0.9073 | **0.9434** |
| Non-singularity | 0.3691 | **0.7366** | 0.5802 |
| Ambiguity cue | 0.6434 | 0.7439 | **0.7579** |

D02 achieves an average precision of 0.9434, AUROC of 0.8982 and F1 of 0.8820 for non-conformance prediction.

Non-conformance remains the primary specification defect investigated in DSHC.

![Defect Prediction Average Precision](outputs/figures/06_defect_baseline_average_precision.png)

![Defect Prediction AUROC](outputs/figures/06_defect_baseline_auroc.png)

## 6. Transformer Feasibility Investigation

DistilBERT training was computationally feasible on an NVIDIA RTX 4050 Laptop GPU using BF16 precision, batch size 8 and an effective batch size of 16.

However, the original five-epoch pilot exhibited prediction collapse despite decreasing training and validation losses.

![DistilBERT Learning Curves](outputs/figures/08_distilbert_pilot_learning_curves.png)

![DistilBERT Classification Performance](outputs/figures/08_distilbert_pilot_epoch_performance.png)

Controlled imbalance-aware experiments produced the following mean nested validation results:

| Configuration | Child micro-F1 | Macro AP | Empty predictions |
|---|---:|---:|---:|
| B03 | 0.0000 | 0.0698 | 100.00% |
| B03-W1 | 0.0486 | 0.1144 | 96.28% |
| B03-W2 | **0.3237** | **0.1646** | **3.41%** |

![Imbalance-Aware Classification](outputs/figures/08C_imbalance_child_micro_f1.png)

![Matched Baseline Comparison](outputs/figures/08D_matched_child_micro_f1.png)

Although inverse-frequency weighting mitigated prediction collapse, B03-W2 predicted only two or three child categories per inspected fold.

The transformer experiments were preserved as exploratory evidence and deferred from the primary experimental configuration.

## 7. Operational Feature Implementation

Five matched feature configurations were implemented for downstream error prediction.

| Estimator | Feature composition | Dimensions |
|---|---|---:|
| E00 | Binary entropy | 1 |
| E01 | Probabilities, support masks and uncertainty | 116 |
| E02 | E01 + predicted label structure | 126 |
| E03 | E02 + linguistic controls | 155 |
| E04 | E03 + predicted non-conformance probability | 156 |

E03 and E04 contain identical shared features, allowing a controlled investigation of the additional predictive value of specification defects.

All 15 fold-specific feature matrices were validated and reconciled with the frozen feature specification.

## 8. Classification Error Distribution

| Outer fold | Records | Errors | Correct | Error rate |
|---|---:|---:|---:|---:|
| 1 | 860 | 687 | 173 | 79.88% |
| 2 | 934 | 791 | 143 | 84.69% |
| 3 | 779 | 713 | 66 | 91.53% |
| Total OOF slots | 2,573 | 2,191 | 382 | 85.15% |

Both error and non-error outcomes are available in every outer development fold. These repeated OOF slots are not independent population observations.

## 9. Approved Experimental Configuration

| Component | Decision |
|---|---|
| Primary classifier | B02 |
| Primary defect predictor | D02 |
| Primary defect | Non-conformance |
| Classification threshold | 0.5 |
| Primary error target | Child exact-set error |
| Primary error comparison | E03 vs E04 |
| Primary selective comparison | S04 vs S05 |

The baseline protocol amendment was explicitly approved using development evidence. The frozen dataset, taxonomy, partitions and research hypotheses remain unchanged.

## 10. Directory Structure

```text
baselines/
├── README.md
├── scripts/
├── configs/
├── models/
├── checkpoints/
├── logs/
└── outputs/
    ├── reports/
    ├── tables/
    ├── figures/
    ├── validated/
    ├── predictions/
    ├── metrics/
    ├── features/
    └── canonical_features/
```

## 11. Final Status

| Component | Status |
|---|---|
| Planned scripts completed | 14/14 |
| Additional investigation scripts | 5 |
| Total completed scripts | 19 |
| Inherited artifacts verified at closure | 286 |
| Frozen artifacts preserved | 422/422 |
| Final semantic validation | 103/103 |
| Scientific closure | Approved |
| Phase 5 implementation | Authorized |

**Phase 4 is complete.**

The results establish the baseline infrastructure and document significant classification reliability limitations. They do not establish the effectiveness of the proposed DSHC method.

Formal hypothesis testing, error-estimator training, reserved calibration and outer test evaluation remain pending.

**Next phase:** Specification Defect and Classification Error Association (RQ1).