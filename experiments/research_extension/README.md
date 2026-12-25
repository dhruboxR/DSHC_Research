# DSHC Research Extension

## Defect-Informed Selective Hierarchical Classification

**Research status:** Scientific evaluation completed.

**Analysis role:** Exploratory extension of the original
Phase 10 independent evaluation.

## Problem Statement

Hierarchical multi-label requirements classification can produce
incorrect, incomplete or empty prediction sets. These failures
limit automation and increase the need for manual review.

DSHC investigates whether requirement-quality defects provide
additional information for identifying classification errors
and managing hierarchical selective decisions.

The extended research investigates the original failure modes,
classification thresholds, contextual representations and the
incremental value of defect information.

## Evaluation Population

| Property | Value |
|---|---:|
| Held-out requirements | 1,726 |
| Leakage components | 75 |
| Outer folds | 3 |
| Development slots | 2,573 |
| Parent categories | 9 |
| Child categories | 40 |
| Classifier configurations | 8 |
| Cluster bootstrap replicates | 10,000 |

The original leakage-controlled evaluation population
and partition structure are preserved.

## Methodology

- Classification failure decomposition.
- Rare-label and training-support analysis.
- Defect information redundancy analysis.
- Gold defect oracle evaluation.
- Alternative defect-variable evaluation.
- Development-only threshold optimization.
- TF-IDF logistic classification.
- Frozen DistilBERT contextual representations.
- Development out-of-fold feature reconstruction.
- Defect-free and defect-informed error estimation.
- Hierarchical action-risk estimation.
- Fixed-coverage selective classification.
- Paired leakage-component bootstrap inference.

The frozen contextual encoder was not fine-tuned.
New supervised estimators and classification thresholds
used development data only.

## Classification Results

| Configuration | Micro-F1 | Macro-F1 | Exact-set accuracy | Empty predictions | Automation eligibility |
|---|---:|---:|---:|---:|---:|
| B02 | 0.2937 | 0.0592 | 0.1929 | 73.29% | 43.34% |
| R-B01 | 0.4335 | 0.1540 | 0.3019 | 51.68% | 68.02% |
| R-B02 | 0.5403 | 0.1588 | 0.4119 | 9.04% | 98.55% |
| R-B03 | 0.5123 | 0.2102 | 0.3355 | 10.72% | 97.80% |
| X06_U05 | 0.4383 | 0.0812 | 0.3233 | 55.97% | 67.03% |
| X06_B05 | 0.4891 | 0.2419 | 0.2520 | 9.33% | 95.02% |
| X06_UT | 0.5696 | 0.1906 | 0.4032 | 8.17% | 98.61% |
| X06_BT | 0.5075 | 0.2482 | 0.2781 | 16.45% | 91.08% |


## Principal Research Findings

1. Empty predictions accounted for 1,265 of the original
   1,393 exact-set errors.

2. Most missed gold labels had training support.

3. Development-selected thresholds substantially improved
   classification performance and automation eligibility.

4. The tuned contextual classifier achieved additional
   observed micro-F1 improvement over tuned TF-IDF.

5. Five of eight configurations supported 80% automation
   coverage in all three outer folds.

6. Predicted non-conformance did not demonstrate consistent
   incremental error-detection improvement.

7. Gold defect oracle and alternative defect variables
   did not establish additional predictive benefit.

8. No feasible classifier achieved the original practical
   defect-informed risk-reduction target at 80% coverage.

9. Rare and training-absent labels remain unresolved
   classification limitations.

## Selective Hierarchical Classification

At matched 80% coverage, the conventional S04 policy
produced the following observed hierarchical risks.

| Configuration | Hierarchical risk |
|---|---:|
| R-B02 | 0.531826 |
| X06_UT | 0.456934 |


The tuned contextual classifier achieved a 0.074891
absolute hierarchical risk reduction and a 14.08%
relative reduction.

The exploratory paired 95% confidence interval for
the absolute reduction was [0.040724, 0.108419].

Automation eligibility does not establish correct
classification, acceptable deployment risk or
a formal operational guarantee.

## Original Primary Hypotheses

| Hypothesis | Original scientific decision |
|---|---|
| H1 | Not estimable due to quasi-complete separation |
| H2 | Registered success criteria not met |
| H3 | Not estimable due to primary coverage infeasibility |

The original Phase 10 decisions remain unchanged.

Phase 11 reuses the original held-out population and
must be interpreted as exploratory research.

## Experiment Structure

| Stage | Description |
|---|---|
| 01 | Classification failure analysis |
| 02 | Defect redundancy analysis |
| 03 | Gold defect oracle |
| 04 | Alternative defect variables |
| 05A-05C | Threshold optimization and traditional classifiers |
| 06A-06E | Frozen contextual classification |
| 06CA | Historical artifact reconciliation |
| 07A-07E | Comparative defect-informed error estimation |
| 08A-08F | Hierarchical selective evaluation |
| 09 | Integrated extended scientific findings |
| 10 | Extended publication figures and tables |
| 11 | Final extended scientific closure |

## Folder Structure

- `scripts/`: Experiment implementations.
- `models/`: Development-trained model artifacts.
- `outputs/features/`: Registered operational features.
- `outputs/predictions/`: Locked prediction records.
- `outputs/tables/`: Scientific and publication result tables.
- `outputs/figures/`: Experiment and publication figures.
- `outputs/reports/`: Scientific reports.
- `outputs/validated/`: Integrity records and manifests.

## Publication Artifacts

- Eight publication figures in 600 DPI PNG format.
- Eight corresponding PDF figures.
- Six publication result tables.
- Fourteen integrated scientific findings.
- Sixteen documented research limitations.

Final publication figures are stored in:

`outputs/figures/publication/`

## Reproducibility

Run the scripts from the research repository root
using the registered Python environment.

    cd ~/ACRS_CONFERENCE_RESEARCH
    source ~/Unofficial\ Thesis/.venv-transformers/bin/activate

Existing locked outputs must not be overwritten.
Use an isolated replication directory for new runs.

The final scientific closure manifest records
verified artifact paths and SHA-256 checksums.

The historical 05B manifest regeneration was
reconciled through Stage 06CA. Original prediction
and embedding locks were preserved. Original
serialized model byte identity was not established
for the regenerated artifacts.

## Research Limitations

The main limitations include the use of one dataset,
exploratory reuse of an evaluated held-out population,
class imbalance, rare-label omissions, limited defect
constructs, conditional bootstrap inference and the
absence of formal operational risk guarantees.

Complete limitations are available in:

`outputs/tables/09_research_limitations.csv`

## Conclusion

Development-selected thresholds and contextual
representations provided substantial observed
classification and automation-eligibility improvements.

The evaluated defect-informed extensions did not
establish consistent incremental predictive or
selective-risk improvement.

Positive and negative results are preserved without
replacing the original primary specifications.

Independent external evaluation is required before
making confirmatory claims about the extensions.
