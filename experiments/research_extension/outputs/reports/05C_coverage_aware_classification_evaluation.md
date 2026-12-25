# Phase 11.05C | Coverage-Aware Classification

Exploratory held-out evaluation of four registered classifier configurations. All alternative thresholds were selected using development-only tuning partitions.

## Integrated classification and coverage results

```
configuration  micro_precision  micro_recall  micro_f1  macro_f1  exact_set_accuracy  empty_prediction_rate  records  automated_eligible  pooled_maximum_coverage  common_coverage_ceiling  feasible_80_folds  coverage_80_feasible_all_folds
          B02         0.759140      0.182053  0.293677  0.059220            0.192932               0.732908     1726                 748                 0.433372                 0.355872                  0                           False
        R-B01         0.689539      0.316142  0.433522  0.154021            0.301854               0.516802     1726                1174                 0.680185                 0.604982                  0                           False
        R-B02         0.536623      0.544095  0.540333  0.158780            0.411935               0.090382     1726                1701                 0.985516                 0.959075                  3                            True
        R-B03         0.477698      0.552347  0.512318  0.210200            0.335458               0.107184     1726                1688                 0.977984                 0.935943                  3                            True
```

## Matched exploratory comparisons

```
reference comparison  child_micro_f1_gain  child_macro_f1_gain  child_precision_change  child_recall_gain  exact_set_accuracy_gain  empty_prediction_reduction  automation_coverage_gain analysis_role
      B02      R-B01             0.139845             0.094802               -0.069601           0.134090                 0.108922                    0.216107                  0.246813   EXPLORATORY
      B02      R-B02             0.246656             0.099560               -0.222517           0.362042                 0.219003                    0.642526                  0.552144   EXPLORATORY
      B02      R-B03             0.218640             0.150980               -0.281441           0.370294                 0.142526                    0.625724                  0.544612   EXPLORATORY
```

## Conditional bootstrap intervals

```
reference comparison                     metric  point_estimate  ci95_lower  ci95_upper  valid_replicates  requested_replicates  interval_available  multiplicity_adjusted analysis_role
      B02      R-B01        child_micro_f1_gain        0.139845    0.114583    0.170042             10000                 10000                True                  False   EXPLORATORY
      B02      R-B01        child_macro_f1_gain        0.094802    0.075717    0.113756             10000                 10000                True                  False   EXPLORATORY
      B02      R-B01          child_recall_gain        0.134090    0.112449    0.159568             10000                 10000                True                  False   EXPLORATORY
      B02      R-B01    exact_set_accuracy_gain        0.108922    0.089663    0.130685             10000                 10000                True                  False   EXPLORATORY
      B02      R-B01 empty_prediction_reduction        0.216107    0.191047    0.245726             10000                 10000                True                  False   EXPLORATORY
      B02      R-B01   automation_coverage_gain        0.246813    0.213465    0.283341             10000                 10000                True                  False   EXPLORATORY
      B02      R-B02        child_micro_f1_gain        0.246656    0.212015    0.285033             10000                 10000                True                  False   EXPLORATORY
      B02      R-B02        child_macro_f1_gain        0.099560    0.084753    0.112164             10000                 10000                True                  False   EXPLORATORY
      B02      R-B02          child_recall_gain        0.362042    0.323020    0.405696             10000                 10000                True                  False   EXPLORATORY
      B02      R-B02    exact_set_accuracy_gain        0.219003    0.177207    0.264733             10000                 10000                True                  False   EXPLORATORY
      B02      R-B02 empty_prediction_reduction        0.642526    0.604556    0.683465             10000                 10000                True                  False   EXPLORATORY
      B02      R-B02   automation_coverage_gain        0.552144    0.498565    0.603344             10000                 10000                True                  False   EXPLORATORY
      B02      R-B03        child_micro_f1_gain        0.218640    0.191234    0.249751             10000                 10000                True                  False   EXPLORATORY
      B02      R-B03        child_macro_f1_gain        0.150980    0.121926    0.171567             10000                 10000                True                  False   EXPLORATORY
      B02      R-B03          child_recall_gain        0.370294    0.327852    0.416887             10000                 10000                True                  False   EXPLORATORY
      B02      R-B03    exact_set_accuracy_gain        0.142526    0.111397    0.177647             10000                 10000                True                  False   EXPLORATORY
      B02      R-B03 empty_prediction_reduction        0.625724    0.580692    0.674854             10000                 10000                True                  False   EXPLORATORY
      B02      R-B03   automation_coverage_gain        0.544612    0.493339    0.595241             10000                 10000                True                  False   EXPLORATORY
```

Coverage feasibility refers to eligible candidate availability, not demonstrated low selective risk. No alternative configuration replaces the original primary classifier. Fresh independent validation is required for renewed confirmatory claims.
