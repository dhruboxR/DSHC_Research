# DSHC Research

## Consolidated Experimental Protocol

Status: TECHNICALLY_VALIDATED_APPROVAL_PENDING

## Research scope

Defect-informed selective hierarchical software requirements classification across unseen projects.

The study investigates a conditional classification task involving known product-quality requirements.

## Dataset

- Primary requirements: 1726
- Primary projects: 82
- Primary leakage components: 75
- Parent characteristics: 9
- Documented child categories: 40
- Observed child categories: 39
- Unsupported child category: SF.SIN

## Experimental design

- Three leakage-controlled outer folds.
- Reserved calibration groups in each outer fold.
- Three development cross-fitting folds.
- Three nested tuning folds.
- 2,573 primary OOF prediction slots.
- No gold annotation inputs in operational estimators.

## Primary research comparisons

- H1: Adjusted non-conformance/error risk difference.
- H2: Average precision improvement, E04 versus E03.
- H3: Hierarchical risk reduction, S05 versus S04.
- H4: Exploratory joint learning comparison.

## Statistical evaluation

- Paired fold-stratified leakage-component bootstrap.
- Proposed 10,000 bootstrap replicates.
- Ordinary 95% confidence intervals.
- Adjusted intervals for three primary estimands.
- No causal or formal risk-guarantee claims.

## Candidate selective policy

- Fine-grained prediction.
- Parent-level back-off.
- Defer for review.
- Separate action-specific expected loss estimators.
- Primary matched coverage of 80%.

## Outstanding approval requirements

- AP01: Source dataset structural integrity (APPROVED)
- AP02: Binary annotation polarity approval (PENDING)
- AP03: Annotation-version limitation acceptance (PENDING)
- AP04: Primary population approval (PENDING)
- AP05: Taxonomy and target encoding approval (PENDING)
- AP06: Duplicate handling policy approval (PENDING)
- AP07: Outer and nested partition approval (PENDING)
- AP08: Baseline configuration approval (PENDING)
- AP09: Evaluation metric and loss approval (PENDING)
- AP10: Statistical inference protocol approval (PENDING)
- AP11: Hypotheses and practical effect approval (PENDING)
- AP12: Selective action and calibration policy approval (PENDING)
- AP13: Dataset and protocol freeze (PENDING)

## Open integration and approval blockers

### FB01: Selective/statistical missing-value contract

Ineligible records may carry undefined action scores or losses, but the current statistical function rejects them.

Required action: Implement eligibility-aware validation and test paired bootstrap behavior.

### FB02: Fine-action naming and eligibility semantics

The FINE candidate can be a parent-only prediction when no child is predicted.

Required action: Define FINE as child-containing or rename it to the initial nonredundant prediction. Keep comparator eligibility consistent.

### FB03: Binary annotation polarity

Explicit numerical polarity evidence remains unapproved for conformance and singularity.

Required action: Review original annotation documentation and record evidence-based approval.

### FB04: Annotation-version suitability

Codebook checksum mismatch, singularity revisions and ambiguity reference differences remain documented but unresolved.

Required action: Approve a version-specific analysis policy and retain mandatory sensitivity analyses.

### FB05: Final scientific protocol approval

12 approval requirements remain pending.

Required action: Review each requirement and document the accepted experimental policy.

## Methodological limitations

- FR01: Calibration reuse. Keep the primary fixed-budget analysis separate. Treat calibration-selected thresholds as empirical policies and evaluate them on held-out test groups.
- FR02: Cross-fold probability comparability. Report fold-specific AP and pooled AP separately. Do not assume all fold-specific scores have identical calibration.
- FR03: Identifier-based tie-breaking. Report tie frequency and perform a prespecified seeded tie-breaking sensitivity when extensive score ties occur.
- FR04: Non-conformance annotation validity. Evaluate the released annotation construct, not independently verified real-world defects.
- FR05: Non-singularity annotation revisions. Keep non-singularity secondary and report unchanged consensus-preserved sensitivity.
- FR06: Ambiguity reference-version disagreement. Keep ambiguity cue prediction exploratory and distinguish each reference version.
- FR07: Prediction-only bootstrap intervals. Intervals remain conditional on fitted models and do not fully capture training variability.
- FR08: Rare and unsupported labels. Retain the full taxonomy and report training-absent label diagnostics.
- FR09: Full-corpus prior exploration. Describe the protocol as specified after dataset exploration, not independent preregistration.
- FR10: Conditional research population. Restrict conclusions to known product-quality requirements within the investigated corpus.
- FR11: Transformer computational budget. Verify hardware and development-only pilot runtime before approving the full budget.

## Freeze status

A checksum-based candidate snapshot exists. It is not an approved immutable dataset release.

Final dataset freeze: PENDING.

Final experimental protocol approval: PENDING.

Modeling approval: PENDING.

No empirical models have been trained.
