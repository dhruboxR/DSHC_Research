# DSHC Research: Integrated Empirical Findings

Population: 1,726 held-out requirements; 75 leakage components.

## Primary hypotheses

- **H1:** QUASI_COMPLETE_SEPARATION; NOT_ESTIMABLE.
- **H2:** ESTIMABLE; REGISTERED_SUCCESS_CRITERIA_NOT_MET.
- **H3:** PRIMARY_COVERAGE_INFEASIBLE; NOT_ESTIMABLE.

## Scientific findings

- **Primary classification limitation:** Child micro-F1=0.293677; empty child rate=0.732908; exact-set error=0.807068.
- **Primary adjusted association not estimable:** QUASI_COMPLETE_SEPARATION.
- **Positive exploratory association:** A01 RD=0.078817; A04 RD range=0.044820 to 0.046213; A05 RD=0.046797.
- **Incremental defect benefit not supported:** H2 AP gain=-0.000534; adjusted CI=[-0.001442, 0.000200].
- **Equal-component sensitivity:** Weighted AP gain=-0.000271; negative subset profiles=11/11.
- **Primary selective coverage limitation:** Pooled ceiling=0.433372; common ceiling=0.355872; 80% feasible folds=0/3.
- **Lower-coverage policy sensitivity:** Feasible descriptive comparisons=3; positive S05 risk reductions=0.
- **Empirical threshold transfer:** Policies exceeding transferred risk targets=2/6.

## Research limitations

- Single-corpus evaluation; no external generalization claim.
- Primary conditional population of product-quality requirements.
- Historical annotation reliability is not transferable.
- Released annotation correctness is not independently established.
- Structural separation prevents primary H1 estimation.
- Exploratory penalized associations lack confirmatory intervals.
- Primary B02 classification has limited child recall.
- Primary 80% selective coverage is infeasible.
- No registered common-range AURC estimate is available.
- Prediction-only bootstrap excludes complete retraining variability.
- Empirical calibration provides no formal risk guarantee.
- SA05, SA09, SA11 and SA12 were explicitly deferred.
- Protocol follows prior corpus exploration; not independent preregistration.
- Practical effect criteria are planning assumptions, not practitioner-validated.

## Conclusion

The evaluated defect-informed configuration did not demonstrate practically meaningful incremental error prediction improvement. Exploratory associations suggest a relationship between defects and error, but the primary adjusted association is not estimable. Primary selective coverage remains infeasible. Lower-coverage results are descriptive and do not replace H3.
