# DSHC Research
## Statistical Evaluation and Inference Protocol

Status: Provisional

### Evaluation population

The candidate population contains 1,726 requirements,
82 projects and 75 represented leakage components.

Each requirement receives exactly one held-out
outer test prediction across three outer folds.

### RQ1: Defect-error association

Investigate associations between released specification
defect labels and held-out child exact-set errors.

Report unadjusted associations and adjusted marginal
risk differences using logistic regression.

Control for text length, gold label multiplicity,
training-only label prevalence, training-absent labels
and outer fold differences.

Gold annotations are diagnostic covariates only.
The analysis does not establish causal effects.

### RQ2: Incremental defect information

The primary comparison is E04 versus E03.

Report the paired average precision difference,
AUROC difference and Brier score reduction.

Both estimators must use identical held-out requirements
and classification error outcomes.

### RQ3: Selective hierarchical prediction

The primary candidate comparison is S05 versus S04
at 80% matched coverage.

Apply the coverage constraint inside each outer fold.
Aggregate risk using retained record counts.

Report hierarchical risk, specificity, correct child
recall, coverage and review cost together.

Calibration-threshold experiments remain separate from
fixed-budget ranking experiments.

### RQ4: Joint learning

Joint learning comparisons remain exploratory
until independent-learning feasibility is established.

### Statistical uncertainty

Use paired, fold-stratified leakage-component bootstrap
resampling with 10,000 proposed replicates.

Recompute nonlinear metrics for each resample.

Report point estimates, confidence intervals,
valid replicate counts and undefined replicate counts.

Prediction-only bootstrap intervals are conditional on
the observed fitted models and cannot fully capture
cross-validation training dependence.

### Multiple comparisons

The three primary candidate estimands are ST01,
ST04 and ST07.

Report ordinary 95% intervals and proposed
Bonferroni-adjusted marginal intervals.

Holm adjustment is available for valid prespecified
p-values. Bootstrap tail fractions are not
automatically treated as hypothesis-test p-values.

### Sensitivity analysis

Evaluate annotation versions, duplicate conflicts,
component weighting, rare-label support, auxiliary
defect training, model seeds and evaluation costs.

Distinguish evaluation-only filtering from retraining.

### Limitations

Formal statistical power is not established.
Formal risk-control guarantees are not established.
External generalization is not established.

This protocol follows complete-corpus dataset exploration
and must not be described as independent preregistration.

No empirical statistical results have been generated.
