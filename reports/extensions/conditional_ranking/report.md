# Ranking hours at the same hospital and the same point in the recording

For each of the 4,420 positive confirmation hours, we calculated the fraction of negative hours it outranked **at the same hospital and exact recorded hour**. Ties receive half credit. Each positive hour contributes equally, and all had a comparison group. This comparison conditions on observation time, which was a strong predictor in the pooled study.

| Model | Mean same-time concordance |
|---|---:|
| Recorded hour | 0.500 |
| Recorded hour and lactate measurement status | 0.561 |
| Decision tree | 0.554 |
| Random forest | 0.620 |
| XGBoost | 0.614 |
| XGBoost with recorded hour | 0.615 |

The clock assigns everyone in one comparison group the same score. Within those groups, the forest ranked a positive hour above a negative one about 62% of the time, counting ties as half. Adding the clock raised XGBoost's same-time concordance by approximately 0.0015. This helps reconcile the time–lactate table's strong pooled AP with the additional information in the full hourly models. The concordance statistic answers a different question from pooled AP. Repeated hours from the same record contribute to multiple time groups.

Run `python scripts/extension_conditional_ranking.py` after the simple lookup benchmarks and clock-augmented model. [Exact estimates for both hospitals and the first 48 hours](results.json) accompany the report.
