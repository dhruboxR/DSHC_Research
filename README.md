# DSHC Research

### Defect-Informed Selective Hierarchical Classification

![Status](https://img.shields.io/badge/Research-Completed-success)
![Python](https://img.shields.io/badge/Python-3.14-3776AB)
![Evaluation](https://img.shields.io/badge/Evaluation-Leakage_Controlled-blue)
![Integrity](https://img.shields.io/badge/Artifact_Integrity-Verified-success)

## Overview

This research investigates hierarchical multi-label software requirements
classification and whether requirement-quality defects provide additional
information for detecting classification errors and improving selective
automated decisions.

The study combines a registered independent empirical evaluation with an
exploratory research extension examining classification failure modes,
threshold sensitivity, contextual representations, and defect-information
utility.

## Research Objectives

- Identify the dominant causes of hierarchical classification failures.
- Evaluate the incremental usefulness of requirement-quality information.
- Investigate classification thresholds and contextual representations.
- Assess hierarchical decision risk under matched automation coverage.
- Establish a reproducible, leakage-controlled empirical evaluation.

## Dataset and Experimental Design

| Property | Value |
|---|---:|
| Dataset | PROMISE++ derived primary population |
| Evaluated requirements | 1,726 |
| Leakage components | 75 |
| Outer evaluation folds | 3 |
| Parent categories | 9 |
| Child categories | 40 |
| Development slots | 2,573 |
| Calibration slots | 879 |
| Extended classifier configurations | 8 |
| Paired cluster bootstrap replicates | 10,000 |

The evaluation uses project-aware, leakage-controlled partitions,
development-only supervised training, reserved calibration, and locked
held-out predictions.

The extended study retains the original evaluation population and is
interpreted as exploratory.

## Research Methodology

```mermaid
flowchart TD
    A[Dataset Auditing and Preparation] --> B[Leakage-Controlled Partitioning]
    B --> C[Baseline Hierarchical Classification]
    B --> D[Requirement Defect Prediction]
    C --> E[Operational Feature Reconstruction]
    D --> E
    E --> F[Defect-Free and Defect-Informed Error Estimation]
    F --> G[Hierarchical Action-Risk Estimation]
    G --> H[Selective Classification]
    H --> I[Independent Empirical Evaluation]
    I --> J[Failure Analysis and Research Extension]
    J --> K[Threshold Tuning and Frozen DistilBERT]
    K --> L[Comparative Statistical Evaluation]
    L --> M[Scientific Closure]
```

The research includes TF-IDF logistic classifiers, frozen DistilBERT
representations, defect prediction, operational error estimation,
hierarchical action-risk estimation, selective classification,
calibration, ablation studies, and paired cluster bootstrap inference.

## Main Results

### Hierarchical Child Classification

| Configuration | Micro-F1 | Macro-F1 | Exact-set accuracy | Empty predictions | Automation eligibility |
|---|---:|---:|---:|---:|---:|
| B02 | 0.2937 | 0.0592 | 19.29% | 73.29% | 43.34% |
| R-B01 | 0.4335 | 0.1540 | 30.19% | 51.68% | 68.02% |
| R-B02 | 0.5403 | 0.1588 | **41.19%** | 9.04% | 98.55% |
| R-B03 | 0.5123 | 0.2102 | 33.55% | 10.72% | 97.80% |
| X06_U05 | 0.4383 | 0.0812 | 32.33% | 55.97% | 67.03% |
| X06_B05 | 0.4891 | 0.2419 | 25.20% | 9.33% | 95.02% |
| X06_UT | **0.5696** | 0.1906 | 40.32% | **8.17%** | **98.61%** |
| X06_BT | 0.5075 | **0.2482** | 27.81% | 16.45% | 91.08% |

B02 is the original TF-IDF baseline. R-B configurations investigate
class weighting and threshold selection. X06 configurations use
frozen DistilBERT representations with logistic classifier heads.

![Classification Performance and Automation Coverage](experiments/research_extension/outputs/figures/publication/10_02_classification_and_coverage.png)

*Figure 1. Exploratory comparison of hierarchical classification performance
and automation eligibility.*

### Selective Hierarchical Classification

At the matched 80% automation coverage target:

| Configuration | Defect-free risk | Defect-informed risk |
|---|---:|---:|
| R-B02 | 0.531826 | 0.531374 |
| R-B03 | 0.528799 | 0.533623 |
| X06_B05 | 0.523841 | 0.524498 |
| X06_UT | 0.456934 | 0.455970 |
| X06_BT | 0.527840 | 0.530403 |

Compared with tuned TF-IDF, the tuned contextual classifier achieved
a **14.08% relative reduction in conventional hierarchical decision risk**.

The absolute reduction was 0.074891, with an exploratory paired 95%
confidence interval of [0.040724, 0.108419].

![Hierarchical Risk Inference](experiments/research_extension/outputs/figures/publication/10_08_hierarchical_risk_inference.png)

*Figure 2. Defect-informed and representation-based risk comparisons at
matched 80% automation coverage.*

Automation eligibility indicates possible automated classification,
not correctness or a formal operational risk guarantee.

### Incremental Defect Information

![Defect Information Evaluation](experiments/research_extension/outputs/figures/publication/10_05_defect_increment_forest.png)

*Figure 3. Paired exploratory average precision differences between
defect-informed and defect-free error estimators.*

## Principal Scientific Findings

1. Empty predictions accounted for 1,265 of the original 1,393
   exact-set classification errors.
2. Development-selected thresholds substantially improved classification
   performance and automation eligibility.
3. Frozen contextual representations provided additional observed
   improvements under matched tuned configurations.
4. Five of eight extended classifier configurations supported 80%
   automation coverage in every outer fold.
5. Predicted non-conformance did not demonstrate consistent incremental
   predictive benefit across the evaluated classifiers.
6. Gold defect oracle and alternative defect-variable evaluations
   did not establish additional predictive improvement.
7. No feasible configuration achieved the original practical target
   for defect-informed hierarchical risk reduction at 80% coverage.

## Original Hypothesis Decisions

| Hypothesis | Research question | Scientific decision |
|---|---|---|
| H1 | Adjusted defect-error association | Not estimable due to quasi-complete separation |
| H2 | Incremental error detection performance | Registered success criteria not met |
| H3 | Hierarchical risk reduction at 80% coverage | Not estimable under the original classifier |

The original primary decisions remain unchanged. Extended results
are exploratory and do not replace the original confirmatory
specification.

## Repository Structure

```text
dshc-research/
├── dataset/
│   ├── exploration/
│   └── preparation/
├── documentation/
├── experiments/
│   ├── baselines/
│   ├── defect_error_association/
│   ├── error_prediction/
│   ├── selective_classification/
│   ├── robustness/
│   ├── independent_evaluation/
│   └── research_extension/
├── replication/
├── .gitignore
└── README.md
```

Individual experiment directories contain detailed documentation,
implementation scripts, registered configurations, model artifacts,
scientific tables, reports, figures, and validation manifests.

### Experiment Documentation

| Research component | Documentation |
|---|---|
| Dataset exploration | [README](dataset/exploration/README.md) |
| Dataset preparation | [README](dataset/preparation/README.md) |
| Baseline classification | [README](experiments/baselines/README.md) |
| Defect-error association | [README](experiments/defect_error_association/README.md) |
| Error prediction | [README](experiments/error_prediction/README.md) |
| Selective classification | [README](experiments/selective_classification/README.md) |
| Robustness evaluation | [README](experiments/robustness/README.md) |
| Independent evaluation | [README](experiments/independent_evaluation/README_phase10.md) |
| Extended research | [README](experiments/research_extension/README.md) |

## Reproducibility

The experiments were conducted using Python, scikit-learn, NumPy,
pandas, Matplotlib, PyTorch, and Hugging Face Transformers.

Experiment scripts are organized by execution stage. Consult each
experiment README before running its scripts.

Large model artifacts require Git LFS.

```bash
git lfs pull
```

Existing registered artifacts and locked predictions must not
be overwritten. New experiments should run in an isolated
replication workspace.

The finalized dependency specification and dataset access
requirements must be verified before independent reproduction.

### Scientific Integrity

| Verification property | Result |
|---|---:|
| Original frozen artifacts verified in Phase 10 | 422 |
| Extended stage records verified | 26 |
| Unique artifact paths verified at final closure | 1,126 |
| Final closure validation checks | 8,625 |
| Failed final closure checks | 0 |
| Historical references reconciled | 2 |
| Integrated scientific findings | 14 |
| Documented extension limitations | 16 |

Final scientific records:

- [Original independent evaluation](experiments/independent_evaluation/outputs/validated/phase10_06_scientific_closure_manifest.json)
- [Integrated extended findings](experiments/research_extension/outputs/validated/09_integrated_extended_findings_manifest.json)
- [Extended scientific closure](experiments/research_extension/outputs/validated/11_extended_scientific_closure_manifest.json)
- [Extended research limitations](experiments/research_extension/outputs/tables/09_research_limitations.csv)

The historical model-refit manifest regeneration is documented
in the extension provenance reconciliation record.

## Research Limitations

The evaluation uses one dataset. The extension reuses the previously
evaluated held-out population and involves exploratory comparisons.
Rare and training-absent labels remain difficult to predict.
The observed selective-risk estimates do not establish formal
operational guarantees.

Independent external validation is required before making
confirmatory claims about the extended methods.

## License and Citation

The research manuscript is currently under preparation.

Third-party datasets, replication materials, and pretrained models
remain subject to their respective access and licensing conditions.

A repository-wide redistribution license and formal publication
citation have not yet been assigned.

---

Scientific evaluation completed. Manuscript preparation in progress.
