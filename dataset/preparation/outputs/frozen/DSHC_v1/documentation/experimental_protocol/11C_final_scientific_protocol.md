# DSHC Research

## Final Scientific Protocol

Status: Researcher approved

## Research scope

Conditional classification of known product-quality software requirements across unseen projects.

## Dataset

- Primary requirements: 1726
- Primary projects: 82
- Leakage components: 75
- Parent dimensions: 9
- Child dimensions: 40
- Observed child dimensions: 39

## Verified annotation semantics

- isConforming = 0: non_conformance
  Evidence: AE00002, AE00137
- isAtomic = 0: non_singularity
  Evidence: AE00005, AE00164, AE00124
- isAmbiguous = 1: ambiguity_cue_present
  Evidence: AE00007, AE00130, AE00189

## Annotation-version restrictions

- Preserve current released annotation values.
- Keep historical rater annotations separate.
- Do not transfer historical reliability to revised labels.
- Report the unmatched codebook checksum.
- Perform mandatory version-sensitivity analysis.

## Experimental design

- Three leakage-controlled outer folds.
- Three cross-fitting folds.
- Three nested tuning folds.
- Reserved calibration groups.
- 45 validated nested partition designs.

## Primary research comparisons

- H1: Adjusted non-conformance/error association.
- H2: E04 minus E03 average precision.
- H3: S04 minus S05 hierarchical risk at 80% coverage.
- H4: Exploratory joint learning comparison.

## Execution restrictions

- Traditional machine learning baselines first.
- No gold annotations as operational inputs.
- No outer test outcomes for model selection.
- No unsupported formal risk guarantee.
- No causal claims.
- No external generalization claims without evaluation.
- Transformer execution requires separate resource approval.

## Approval register

- AP01: APPROVED.
  Source and historical artifact checksums verified.
- AP02: APPROVED.
  All three numerical annotation mappings supported by explicit documentary evidence.
- AP03: APPROVED.
  Version-specific limitations and mandatory sensitivity analyses documented.
- AP04: APPROVED.
  Primary conditional population of 1726 requirements retained.
- AP05: APPROVED.
  Nine parents and forty child dimensions retained.
- AP06: APPROVED.
  Retain duplicate records; preserve shared leakage groups and conflict sensitivity flags.
- AP07: APPROVED.
  Reuse three outer folds and 45 validated nested partition designs.
- AP08: APPROVED.
  Traditional baselines first; transformer budget remains conditional on development-only feasibility.
- AP09: APPROVED.
  Use standard metrics and documented custom omission-aware hierarchical loss.
- AP10: APPROVED.
  Use conditional paired component bootstrap inference; association fitting remains an implementation task.
- AP11: APPROVED.
  Use proposed practical effect thresholds as planning criteria, not practitioner-validated costs.
- AP12: APPROVED.
  Use action-specific loss models, corrected eligibility utilities and empirical calibration.
- AP13: APPROVED.
  Create a versioned checksum-controlled snapshot following explicit approval.

## Implementation requirements

- IR01: Environment and hardware validation
- IR02: Checkpoint revision verification
- IR03: Traditional classification baseline
- IR04: Actual cross-fitted predictions
- IR05: Operational uncertainty feature computation
- IR06: Adjusted association regression
- IR07: Error-estimator fitting
- IR08: Action-risk regression fitting
- IR09: Common-range selective AURC
- IR10: Nonlinear equal-component weighting
- IR11: Probability recalibration
- IR12: Complete transformer resource budget
- IR13: Near-duplicate semantic review
- IR14: Cross-fitted versus refitted score shift

## Scientific limitations

The annotation definitions are verified, but their independent semantic correctness is not established.

The experimental protocol follows prior complete-corpus exploration and is not independent preregistration.

The proposed practical improvement thresholds are research planning assumptions.

No empirical models or research hypotheses have been evaluated.
