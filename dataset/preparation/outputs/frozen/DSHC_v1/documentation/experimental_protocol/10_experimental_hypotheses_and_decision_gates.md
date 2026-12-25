# DSHC Research
## Experimental Hypotheses and Research Decision Gates

Status: Provisional

### Primary hypotheses

H1 investigates adjusted associations between
non-conformance and hierarchical classification errors.

H2 investigates the incremental error-detection value
of predicted non-conformance through E04 versus E03.

H3 investigates defect-informed selective hierarchical
prediction through S05 versus S04 at matched 80% coverage.

H4 investigates joint learning and remains exploratory.

### Proposed practical effect criteria

- Adjusted risk difference: at least 0.03.
- Average precision improvement: at least 0.03.
- Hierarchical risk reduction: at least 0.02.
- Maximum specificity loss: 0.05.
- Maximum correct child recall loss: 0.02.

These are proposed planning thresholds and are not
validated practitioner preferences.

### Action-specific risk estimation

Exact-set error probability is insufficient for
estimating the expected loss of parent back-off.

Separate Ridge regression estimators will predict
fine-grained and parent-level action losses.

The control models use E03 features.

The defect-informed models use E04 features.

Candidate predictions, model configuration and
evaluation conditions must remain matched.

The initial policy permits fine-grained predictions,
whole-prediction parent back-off and review.

Branch-specific mixed back-off is deferred.

### Statistical evidence

Report ordinary 95% confidence intervals and
Bonferroni-adjusted intervals for the three primary
hypothesis estimands.

Distinguish statistical evidence of a positive effect
from evidence of practically meaningful improvement.

Specificity and recall tolerances are descriptive
success criteria rather than established statistical
noninferiority guarantees.

### Decision gates

G01: Dataset and protocol suitability.

G02: Defect-error association.

G03: Incremental defect prediction value.

G04: Selective hierarchical benefit.

G05: Generalization and robustness.

Negative and inconclusive results must be reported.
No proposed method is assumed to be effective.

### Computational feasibility

Traditional baselines are implemented before the
complete transformer experiment.

Transformer feasibility must be assessed using
development-only experiments before outer test access.

### Current approval status

Dataset freeze, annotation approval and final
experimental protocol approval remain pending.

No predictive model training has been performed.
