# DSHC Baseline Protocol Amendment

**Amendment:** DSHC_v1_Baseline_Amendment_01

**Approval date:** 2026-12-12T18:41:55.725680+00:00

## Decision

B02 is approved as the primary classification fallback.
D02 is approved as the primary non-conformance predictor.

B01, D00 and D01 remain traditional comparators.

## Development Evidence

- B02 mean child micro-F1: 0.2263
- B02 mean exact-set error: 0.8537
- D02 non-conformance AP: 0.9434
- D02 non-conformance AUROC: 0.8982

B03 exhibited empty prediction collapse under the
tested unweighted training configuration.

Weighted variants reduced empty predictions, but W2
emitted only two or three child categories per inspected
nested validation fold.

Weighted probability interpretation remains unresolved.

## Scope and Limitations

This decision uses development evidence rather than
independent outer test outcomes.

The exploratory transformer results do not establish
general superiority of traditional classifiers.

The computational budget is feasible in principle,
but full transformer experiments remain deferred.

## Preserved Experimental Design

The frozen dataset, annotation policies, taxonomy,
partitions, research questions and hypotheses remain
unchanged.

The primary error-estimator comparison remains E03/E04.
The primary selective comparison remains S04/S05.

## Authorization

Development feature implementation is authorized.

Reserved calibration access, outer test evaluation
and full transformer execution remain prohibited.

No empirical research hypothesis has been tested.

The original frozen protocol and authorization
configuration remain unchanged.
