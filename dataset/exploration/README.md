# PROMISE++ Dataset Exploration and Feasibility Assessment

**DSHC: Defect-Informed Selective Hierarchical Classification Research | Phase 2**

![Status](https://img.shields.io/badge/Phase%202-Completed-brightgreen)
![Dataset](https://img.shields.io/badge/Dataset-PROMISE%2B%2B-blue)
![Audits](https://img.shields.io/badge/Audits-18%2F18-brightgreen)
![Suitability](https://img.shields.io/badge/Suitability-Conditional-orange)

## 1. Overview

This phase investigates the suitability of the PROMISE++ dataset for defect-informed selective hierarchical software requirements classification.

The objective is to establish a reliable experimental foundation by examining dataset integrity, specification quality annotations, hierarchical label distributions, annotation reliability, data leakage and statistical evaluation feasibility before model development.

### Research Direction

**Defect-Informed Selective Hierarchical Software Requirements Classification: An Empirical Evaluation Across Unseen Projects**

The research investigates whether specification quality defects can help identify classification errors and improve selective hierarchical predictions on unseen software projects.

## 2. Dataset Description

PROMISE++ extends the original PROMISE+ dataset with specification quality annotations and classification categories aligned with text-assessable constructs from ISO/IEC/IEEE 29148:2018 and ISO/IEC 25010:2023.

| Attribute | Value |
|---|---:|
| Total records | 3,650 |
| Software projects | 88 |
| Dataset attributes | 13 |
| Actual software requirements | 3,479 |
| Non-requirements | 171 |
| Pilot records | 199 |
| Product-quality requirements | 1,861 |
| Product-quality characteristics | 9 |
| Defined sub-characteristics | 40 |
| Observed sub-characteristics | 39 |
| Mean requirement length | 22.71 words |

**Reference:** Ben Ayed et al., *PROMISE++: A Dataset and Reference Evaluation for Requirements Classification Aligned With Text-Assessable Constructs of ISO/IEC/IEEE 29148:2018 and ISO/IEC 25010:2023*, IEEE Access, 2026.

- [Research Paper](https://doi.org/10.1109/ACCESS.2026.3752884)
- [Dataset Repository](https://doi.org/10.5281/zenodo.23986718)
- [Replication Package](https://osf.io/x7ecw/)

### Dataset Attributes

| Attribute | Description |
|---|---|
| `requirementID` | Unique requirement identifier |
| `projectID` | Software project identifier |
| `requirementText` | Natural language requirement |
| `_OriginalClass_` | Original classification label |
| `pilotFlag` | Pilot annotation indicator |
| `requirementType` | Requirement classification type |
| `constraintCategory` | Constraint classification |
| `isConforming` | Specification conformance |
| `isAtomic` | Requirement singularity |
| `isAmbiguous` | Ambiguity indicator |
| `hasQualityProperty` | Quality-property indicator |
| `characteristic` | Product-quality characteristic |
| `subCharacteristic` | Fine-grained quality classification |

## 3. Exploration Workflow

A total of 18 scripts were executed during this phase.

| Script | Investigation |
|---|---|
| 00 | Dataset and replication inventory |
| 01A | Encoding and version verification |
| 01B | Forensic CSV diagnostics |
| 01C | Dataset reconciliation |
| 02 | Schema and data quality audit |
| 03 | Classification label distribution |
| 04 | Specification quality defect analysis |
| 05 | Taxonomy and codebook audit |
| 06 | Multi-label dependency analysis |
| 07 | Annotation reliability assessment |
| 07B | Independent reliability verification |
| 08 | Project distribution and provenance |
| 09 | Duplicate, conflict and leakage analysis |
| 10 | Defect-classification associations |
| 11 | Annotation circularity and shortcuts |
| 12 | Project-disjoint partition feasibility |
| 13 | Statistical evaluation feasibility |
| 14 | Final dataset suitability assessment |

All analyses preserved the original source files. No records were removed, no classification labels were modified, and no predictive models were trained.

## 4. Major Findings

### 4.1 Dataset Integrity and Research Population

The dataset was successfully reconciled across three acquired versions, with localized encoding corrections and documented metadata differences.

The provisional research population consists of **1,726 non-pilot product-quality requirements across 82 projects**, including 185 requirements with multiple sub-characteristics.

![Research population](outputs/figures/14_final_population_profile.png)

### 4.2 Hierarchical Classification

The documented product-quality taxonomy contains nine characteristics and 40 sub-characteristics.

- Zero parent-child hierarchy violations.
- 39 observed sub-characteristics.
- One zero-support sub-characteristic: `SF.SIN`.
- 25 observed sub-characteristics have fewer than 30 examples in the candidate population.
- Two sub-characteristics occur in only one project.

![Hierarchical label support](outputs/figures/05_child_support_by_parent.png)

### 4.3 Specification Quality and Annotation Reliability

Three specification defect variables were investigated within the candidate research population.

| Defect | Records | Original inter-rater κ |
|---|---:|---:|
| Non-conformance | 1,138 | 0.9831 |
| Non-singularity | 687 | 0.9436 |
| Ambiguity | 1,171 | 0.3456 |

Conformance demonstrates the strongest annotation stability. Singularity requires sensitivity analysis because 26.63% of original consensus annotations differ from the released labels across the full quality-assessed population. Ambiguity remains exploratory due to weaker original agreement and reference-version differences.

![Annotation reliability](outputs/figures/14_quality_annotation_reliability.png)

### 4.4 Duplicate Requirements and Data Leakage

The analysis identified 87 normalized duplicate groups affecting 174 records. All groups occur across projects, and 47 contain conflicting nonblank annotations.

A conservative leakage-grouping strategy using normalized duplicates and character n-gram cosine similarity of at least 0.85 reduced the 88 projects to 78 connected components.

Candidate grouped partitions produced zero detected duplicate violations, near-duplicate violations at the tested threshold and author-reference leakage-group violations.

![Leakage grouping sensitivity](outputs/figures/09_leakage_group_sensitivity.png)

### 4.5 Annotation Dependencies and Linguistic Shortcuts

Specification defects demonstrate associations with simple linguistic features and classification multiplicity.

| Linguistic feature | Associated defect | Phi |
|---|---|---:|
| Contains "and" | Non-singularity | 0.5040 |
| Missing mandatory modal | Non-conformance | 0.4635 |
| Word count above 20 | Non-singularity | 0.4181 |

These findings establish the need for linguistic control baselines when evaluating defect-informed classification. Observed associations do not establish annotation circularity or predictive effectiveness.

![Linguistic shortcut associations](outputs/figures/11_linguistic_shortcut_associations.png)

### 4.6 Statistical and Experimental Feasibility

Three-fold grouped evaluation provides stronger per-fold fine-grained label support than the investigated five-fold design.

| Criterion | 3-fold | 5-fold |
|---|---:|---:|
| Minimum test records | 507 | 324 |
| Child labels with ≥5 test positives per fold | 14 | 11 |
| Child labels with ≥10 test positives per fold | 9 | 4 |
| Minimum calibration components | 10 | 12 |

![Fine-grained evaluation support](outputs/figures/13_finegrained_evaluation_support.png)

Limited calibration components, project dependence and rare-label scarcity restrict statistical precision and formal risk-control claims.

## 5. Research Question Feasibility

| RQ | Research objective | Status |
|---|---|---|
| RQ1 | Association between specification defects and classification errors | Conditionally feasible |
| RQ2 | Incremental value of predicted defect signals | Conditionally feasible |
| RQ3 | Defect-informed selective hierarchical prediction | Feasible with restricted claims |
| RQ4 | Joint classification and quality assessment | Exploratory |

These assessments concern research feasibility rather than demonstrated model effectiveness.

## 6. Directory Structure

```text
exploration/
├── README.md
├── scripts/
│   └── 18 exploration scripts
└── outputs/
    ├── reports/
    ├── tables/
    ├── figures/
    └── validated/
        ├── Promise++_utf8_candidate.csv
        ├── 01C_dataset_provenance_manifest.json
        └── 14_final_dataset_suitability_manifest.json
```

## 7. Reproducibility

The exploration was conducted using Python, Pandas, NumPy, SciPy, Scikit-learn and Matplotlib.

```bash
cd ~/ACRS_CONFERENCE_RESEARCH

source ~/Unofficial\ Thesis/.venv-transformers/bin/activate

python dataset/exploration/scripts/14_final_dataset_suitability.py
```

The final assessment requires the outputs generated by scripts 00 through 13.

## 8. Final Assessment

| Component | Status |
|---|---|
| Dataset exploration | Completed |
| Structural integrity | Passed |
| Taxonomy verification | Passed |
| Detected leakage control | Conditional pass |
| Annotation reliability | Conditional |
| Formal statistical power | Not established |
| Formal risk guarantees | Not established |
| Dataset suitability | Conditionally suitable |
| Modeling approval | Pending |

PROMISE++ provides a promising foundation for investigating defect-informed hierarchical classification. However, annotation-version differences, semantic verification, fine-grained label scarcity and calibration limitations must be addressed in the experimental protocol.

**Next Phase:** Dataset Preparation and Experimental Protocol Design.


