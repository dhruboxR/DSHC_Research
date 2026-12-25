# DSHC Research
## Baseline and Control Feature Specification

Status: Provisional

### Classification baselines

- B01: Training-label prevalence.
- B02: TF-IDF with Logistic Regression.
- B03: DistilBERT with independent parent and child outputs.
- B04: B03 predictions with ancestor closure.

### Specification defect baselines

- D00: Training defect prevalence.
- D01: Linguistic controls with Logistic Regression.
- D02: TF-IDF with Logistic Regression.
- D03: Independent DistilBERT binary prediction.

Non-conformance is the primary defect candidate.
Non-singularity requires annotation-version sensitivity.
Ambiguity cue prediction remains exploratory.

### Primary incremental-value comparison

E03: Classification uncertainty, training support,
predicted multiplicity, label frequency and linguistic controls.

E04: E03 plus predicted non-conformance probability.

All other experimental conditions must remain matched.

### Operational restrictions

- No gold defect annotations in operational estimators.
- No gold parent labels supplied to child classifiers.
- Learned transformations use permitted training data.
- Crossfit holdout groups remain excluded from model tuning.
- Calibration and outer test groups remain excluded from fitting.
- Meta-model hyperparameters are prespecified.
- Training-absent labels remain in evaluation targets.
- Source-version and annotation uncertainty must be reported.

### Computational policy

Traditional ML baselines precede transformer experiments.
The transformer checkpoint and execution budget require
verification before training begins.

### Approval

Model configurations remain provisional.
Evaluation metrics and hierarchical loss are pending.
Binary annotation polarity approval remains pending.
No model training has been performed.
