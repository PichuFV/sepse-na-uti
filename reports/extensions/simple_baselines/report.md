# How informative are recording time and a single measurement indicator?

We fitted four small lookup tables using the original 250,000 sampled training hours. Each cell's positive-hour fraction is shrunk towards training prevalence with a fixed prior weight of 100 hours. The clock is the position of the current row in the recording. The lactate flag turns on once the chart contains a lactate result. It uses no lactate concentration. Both inputs are available by the hour being scored.

| Predictors | Confirmation AP | A | B |
|---|---:|---:|---:|
| Constant | 0.01137 | 0.01365 | 0.00897 |
| Whether lactate has been measured | 0.01666 | 0.01896 | 0.01353 |
| Current recorded hour | 0.04010 | 0.04533 | 0.03418 |
| Recorded hour and whether lactate has been measured | **0.04562** | **0.05017** | **0.03941** |

The constant gives the positive-hour prevalence in each evaluation set. Average precision (AP) measures how concentrated positive hours are near the top of the ranking. The original XGBoost achieved 0.04161 on the same confirmation records. Its original feature set deliberately omitted elapsed time.

The recording-hour bands are 1, 2–6, 7–12, 13–24, 25–48, 49–72, 73–120 and 121+. Training estimates rose from 0.80% at hours 25–48 to 5.53% at 49–72. Longer stays supply more hours, and continued observation determines which records can enter a later band. With delayed recording, elapsed recorded time and time since ICU admission differ. These distributions and the construction of the six-hour outcome matter when interpreting a clock-based gain.

Run `python scripts/extension_simple_baselines.py`. The [cell counts, rates and exact results](results.json) include all 16 cells of the combined benchmark.
