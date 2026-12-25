# DSHC Phase 8: Integrated Robustness Findings

## Evidence scope

Development-only classifier robustness and retrospective in-sample downstream diagnostics.

## Main findings

- **RF01**: Class weighting improves child classification relative to B02 on development OOF predictions. (DEVELOPMENT_SUPPORTED)
- **RF02**: Nested threshold selection substantially increases classification coverage feasibility. (DEVELOPMENT_SUPPORTED)
- **RF03**: Original B02 cannot satisfy the registered 80% development coverage target. (DEVELOPMENT_SUPPORTED)
- **RF04**: Adding predicted defect probability produces small fitted error-score changes. (IN_SAMPLE_DIAGNOSTIC)
- **RF05**: Conventional and defect-informed action-risk rankings remain highly correlated. (IN_SAMPLE_DIAGNOSTIC)
- **RF06**: Defect-informed policy effects are mixed at common 20% coverage. (IN_SAMPLE_DIAGNOSTIC)
- **RF07**: S05 has marginally lower observed risk at 80% coverage for both nested-threshold configurations. (IN_SAMPLE_DIAGNOSTIC)
- **RF08**: Independent benefit from defect information has not been established. (UNRESOLVED)

## Limitations

- Action-risk and error estimators evaluated on their own fitting populations. Separate independent evaluation before inference.
- Original B02 cannot achieve 80% development coverage. Preserve primary target and report infeasibility.
- Stronger classifier variants were investigated after observing baseline development weaknesses. Treat variants as exploratory robustness analyses.
- Defect-informed improvements are small and mixed. Preserve unfavorable findings and avoid claims of consistent superiority.
- Hierarchical decision loss is a custom metric. Report its definition, standard hierarchical metrics and backoff sensitivity separately.
- Full transformer experiments remain deferred. Limit conclusions to evaluated classifier families.
- Development OOF slots include repeated requirements across outer folds. Do not treat pooled development slots as independent observations.
- Alternative annotation populations and secondary selective policies require final reconciliation. Complete registered sensitivity and integration requirements before final execution.
- Primary adjusted association models encountered structural separation in Phase 5. Preserve the registered primary specification and explicitly report non-estimability if it persists.

## Scientific conclusion

Threshold selection addresses much of the development coverage bottleneck. However, an independent advantage from defect-informed error or action-risk estimation has not been established.

The original classifier, primary hypotheses, S04/S05 comparison and 80% coverage target remain unchanged.

Formal hypothesis testing and reserved partition access remain blocked.
