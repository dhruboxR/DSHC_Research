# Phase 11.03 | Gold Defect Oracle Evaluation

Exploratory evaluation of the original development-trained E07 oracle.

Original Phase 10 conclusions are preserved. Gold annotations are unavailable as operational prediction inputs.

## Performance

```
   scope estimator  records  error_records  error_prevalence  average_precision    auroc  brier_score  log_loss  discrimination_estimable  oracle_only analysis_role
  POOLED       E03     1726           1393          0.807068           0.976805 0.939649     0.078948  0.339522                      True        False   EXPLORATORY
  POOLED       E04     1726           1393          0.807068           0.976271 0.939438     0.079900  0.345345                      True        False   EXPLORATORY
  POOLED       E07     1726           1393          0.807068           0.975464 0.940076     0.081668  0.357830                      True         True   EXPLORATORY
NONEMPTY       E03      461            128          0.277657           0.320396 0.515883     0.284112  1.187879                      True        False   EXPLORATORY
NONEMPTY       E04      461            128          0.277657           0.316300 0.518440     0.287802  1.207635                      True        False   EXPLORATORY
NONEMPTY       E07      461            128          0.277657           0.323430 0.522311     0.294638  1.258428                      True         True   EXPLORATORY
```

## Paired exploratory bootstrap

```
   scope reference comparison  point_estimate  requested_replicates  valid_replicates  undefined_replicates  valid_fraction  ci95_lower  ci95_upper  interval_available  multiplicity_adjusted analysis_role
  POOLED       E03        E04       -0.000534                 10000             10000                     0             1.0   -0.001244    0.000117                True                  False   EXPLORATORY
  POOLED       E03        E07       -0.001341                 10000             10000                     0             1.0   -0.003489    0.000870                True                  False   EXPLORATORY
  POOLED       E04        E07       -0.000807                 10000             10000                     0             1.0   -0.002950    0.001381                True                  False   EXPLORATORY
NONEMPTY       E03        E04       -0.004096                 10000             10000                     0             1.0   -0.015635    0.002989                True                  False   EXPLORATORY
NONEMPTY       E03        E07        0.003034                 10000             10000                     0             1.0   -0.013060    0.016048                True                  False   EXPLORATORY
NONEMPTY       E04        E07        0.007130                 10000             10000                     0             1.0   -0.008148    0.021673                True                  False   EXPLORATORY
```

E07 is a diagnostic oracle, not a guaranteed performance upper bound. The confidence intervals are exploratory and do not capture full model retraining variability.
