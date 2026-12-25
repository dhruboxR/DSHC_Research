# Phase 11.04 | Alternative Defect Evaluation

Development-only training of three exploratory alternative defect configurations across three folds.

Original Phase 10 findings remain unchanged.

## Defect prediction performance

```
               defect  records  positive_records  prevalence  average_precision    auroc  brier_score
      non_conformance     1726              1138    0.659328           0.954422 0.923866     0.107124
      non_singularity     1726               687    0.398030           0.604600 0.736484     0.205175
ambiguity_cue_present     1726              1171    0.678447           0.787797 0.638479     0.207695
```

## Error detection performance

```
   scope estimator  records  error_records  error_prevalence  average_precision    auroc  brier_score  log_loss analysis_role
  POOLED       E03     1726           1393          0.807068           0.976805 0.939649     0.078948  0.339522   EXPLORATORY
  POOLED       E04     1726           1393          0.807068           0.976271 0.939438     0.079900  0.345345   EXPLORATORY
  POOLED    X04_NS     1726           1393          0.807068           0.976426 0.940175     0.077053  0.338602   EXPLORATORY
  POOLED    X04_AC     1726           1393          0.807068           0.976801 0.940297     0.078508  0.347833   EXPLORATORY
  POOLED   X04_ALL     1726           1393          0.807068           0.975578 0.939647     0.077964  0.355138   EXPLORATORY
NONEMPTY       E03      461            128          0.277657           0.320396 0.515883     0.284112  1.187879   EXPLORATORY
NONEMPTY       E04      461            128          0.277657           0.316300 0.518440     0.287802  1.207635   EXPLORATORY
NONEMPTY    X04_NS      461            128          0.277657           0.324745 0.524962     0.277408  1.191133   EXPLORATORY
NONEMPTY    X04_AC      461            128          0.277657           0.323854 0.520176     0.283223  1.225096   EXPLORATORY
NONEMPTY   X04_ALL      461            128          0.277657           0.323392 0.526968     0.281874  1.255925   EXPLORATORY
```

## Exploratory paired bootstrap

```
   scope reference comparison  point_estimate  ci95_lower  ci95_upper  valid_replicates  requested_replicates  valid_fraction  interval_available  multiplicity_adjusted analysis_role
  POOLED       E03     X04_NS       -0.000379   -0.001440    0.000417             10000                 10000             1.0                True                  False   EXPLORATORY
  POOLED       E04     X04_NS        0.000155   -0.000982    0.001008             10000                 10000             1.0                True                  False   EXPLORATORY
  POOLED       E03     X04_AC       -0.000004   -0.000495    0.000853             10000                 10000             1.0                True                  False   EXPLORATORY
  POOLED       E04     X04_AC        0.000530   -0.000006    0.001461             10000                 10000             1.0                True                  False   EXPLORATORY
  POOLED       E03    X04_ALL       -0.001227   -0.003449    0.000620             10000                 10000             1.0                True                  False   EXPLORATORY
  POOLED       E04    X04_ALL       -0.000693   -0.002538    0.000671             10000                 10000             1.0                True                  False   EXPLORATORY
NONEMPTY       E03     X04_NS        0.004349   -0.009527    0.019054             10000                 10000             1.0                True                  False   EXPLORATORY
NONEMPTY       E04     X04_NS        0.008445   -0.006399    0.026308             10000                 10000             1.0                True                  False   EXPLORATORY
NONEMPTY       E03     X04_AC        0.003458   -0.006584    0.017412             10000                 10000             1.0                True                  False   EXPLORATORY
NONEMPTY       E04     X04_AC        0.007554   -0.004788    0.026681             10000                 10000             1.0                True                  False   EXPLORATORY
NONEMPTY       E03    X04_ALL        0.002996   -0.018695    0.029206             10000                 10000             1.0                True                  False   EXPLORATORY
NONEMPTY       E04    X04_ALL        0.007092   -0.011062    0.033251             10000                 10000             1.0                True                  False   EXPLORATORY
```

Intervals are conditional on existing fitted models, without multiplicity adjustment. The experiment was designed after the original test evaluation and requires fresh data for confirmatory claims.
