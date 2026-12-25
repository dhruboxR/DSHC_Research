# DSHC: Independent Empirical Evaluation

## Research objective

Investigate whether predicted requirement defects contribute
incremental information to hierarchical classification error
prediction and selective automated decision-making.

## Evaluation design

- Dataset: PROMISE++
- Held-out population: 1,726 product-quality requirements
- Projects: 82
- Leakage components: 75
- Taxonomy: 9 parent and 40 child labels
- Project- and leakage-component-disjoint outer evaluation
- Three outer folds with reserved calibration
- 10,000-replicate paired component bootstrap
- Primary models and thresholds fixed before outer-test execution

## Results

| Primary hypothesis | Empirical result | Conclusion |
|---|---|---|
| H1: Adjusted defect-error association | Quasi-complete separation | Not estimable |
| H2: Incremental AP gain | -0.000534 | Practical improvement not supported |
| H3: Hierarchical risk reduction at 80% coverage | Infeasible in all folds | Not estimable |

The H2 multiplicity-adjusted confidence interval was
[-0.001442, 0.000200], below the registered practical
improvement target of 0.03.

### Hierarchical classification

| Metric | Parent | Child |
|---|---:|---:|
| Micro-F1 | 0.4829 | 0.2937 |
| Macro-F1 | 0.2376 | 0.0592 |
| Precision | 0.8370 | 0.7591 |
| Recall | 0.3394 | 0.1821 |

![Hierarchical classification](outputs/figures/phase10_05_01_hierarchical_classification.png)

### Error prediction

Conventional error prediction achieved 0.976805 AP,
compared with 0.976271 for the defect-informed estimator.
The incremental benefit was not supported across the primary,
equal-component and evaluation subset analyses.

![Primary H2 inference](outputs/figures/phase10_05_03_primary_H2_inference.png)

### Coverage limitation

Pooled automation eligibility was 43.34%, with a common
fold-specific ceiling of 35.59%. The primary 80% coverage
target was infeasible.

![Automation coverage ceiling](outputs/figures/phase10_05_02_coverage_ceiling.png)

### Exploratory association

Unadjusted defect-error risk difference was +7.88 percentage
points. Penalized adjusted estimates ranged from +4.48 to
+4.62 percentage points. These exploratory estimates do not
replace the undefined primary H1 result.

All 21 requirements with a training-absent gold label
were classified incorrectly.

## Additional figures

- [Error detection and recalibration](outputs/figures/phase10_05_04_error_detection_calibration.pdf)
- [Selective risk and threshold transfer](outputs/figures/phase10_05_05_selective_risk_threshold_transfer.pdf)
- [Exploratory association and label support](outputs/figures/phase10_05_06_association_label_support.pdf)
- [H2 robustness](outputs/figures/phase10_05_07_H2_robustness.pdf)

## Main conclusion

The evaluated DSHC configuration did not demonstrate a
practically meaningful incremental error prediction benefit.
Exploratory defect-error associations do not establish
confirmatory evidence or improved selective performance.

## Limitations

This is a single-corpus evaluation with annotation-version
limitations, sparse child labels, structural separation and
restricted automation eligibility. Empirical calibration
provides no formal risk guarantee. Four training-dependent
sensitivity extensions were explicitly deferred.

## Artifacts

- `scripts/`: Registered experimental and evaluation scripts
- `configs/`: Scientific contracts and authorization records
- `outputs/tables/`: Complete empirical and publication tables
- `outputs/figures/`: Seven figures in PNG and vector PDF formats
- `outputs/validated/`: Checksum-controlled result manifests

Empirical evaluation completed. Original primary
specifications and negative findings preserved.
