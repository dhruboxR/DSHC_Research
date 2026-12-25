# DSHC Research
## Evaluation Metrics and Hierarchical Loss

Status: Provisional

### Classification evaluation

Parent and child classification will be evaluated separately.

Child micro-F1 is the proposed primary classification metric.
Macro-F1, exact match, Jaccard similarity, Hamming loss,
MCC and probability metrics provide complementary evidence.

All documented target dimensions remain in the evaluation.
Training-absent labels must not be removed from gold targets.

### Error estimation

The primary error target is child exact-set error.

An error occurs whenever the predicted child-label set
differs from the complete gold child-label set.

Omissions and false-positive predictions both count as errors.

The primary error-detection metric is average precision.

The primary incremental comparison is E03 versus E04.

### Hierarchical decision loss

A correct fine-grained child prediction has zero cost.
A correct parent back-off has provisional cost 0.5.
An omitted child or unmatched prediction has unit cost.

Each parent-only prediction can match at most one
otherwise-unmatched gold child.

Redundant ancestors are removed before loss calculation.

The proposed loss is a custom evaluation measure,
not an established standardized metric.
Standard hierarchical F1 is reported separately.

### Selective prediction

Evaluate fine-grained predictions, parent back-off,
mixed hierarchical predictions and deferred decisions.

Report selective risk, coverage, specificity,
correct child recall and review rate together.

Do not interpret full abstention as zero risk.

Compare methods at matched coverage budgets.
Report actual held-out coverage when using
thresholds selected on reserved calibration data.

### Sensitivity analysis

Evaluate back-off and review costs of 0.25, 0.50 and 0.75.

These costs represent hypothetical evaluation preferences,
not empirically measured practitioner costs.

### Statistical evaluation

Use paired comparisons on shared outer test requirements.
Account for leakage-component dependence.

The statistical inference procedure is defined in Script 09.

### Restrictions

No model configuration is selected using outer test outcomes.
Gold annotations are not operational prediction inputs.
Calibration and test groups remain protected.
Formal statistical power and risk guarantees are not established.

No model training has been performed.
