# Sepsis dataset inspection

The local dataset contains **40,336 patient records and 1,552,210 hourly rows**. All files passed the implemented structural and label checks. The main analysis constraints are uneven measurement coverage, delayed recording starts, and short positive-label tails. These findings support the [descriptive analysis plan](analysis-plan.md).

The inspection read every PSV file without changing raw data. Counts below are local measurements, not figures copied from the challenge publication. An individual file is treated as a patient record; the audit cannot independently establish identities across separate admissions.

## Dataset inventory

| Measure | Source A | Source B | Combined |
|---|---:|---:|---:|
| Patient records | 20,336 | 20,000 | 40,336 |
| Hourly rows | 790,215 | 761,995 | 1,552,210 |
| Records with any positive label | 1,790 | 1,142 | 2,932 |
| Fraction of records with any positive label | 8.80% | 5.71% | 7.27% |
| Positive hourly rows | 17,136 | 10,780 | 27,916 |
| Fraction of hourly rows positive | 2.17% | 1.41% | 1.80% |
| Median recorded hours per record | 39 | 38 | 38 |
| Records starting after ICU hour 1 | 7,497 | 1,296 | 8,793 |

Each file has the same 41 columns: 40 input variables and `SepsisLabel`. Recorded lengths range from 8 to 336 rows. The combined interquartile range is 24–47 rows. Recorded duration and ICU time since admission differ for delayed-start records.

![Patient and hourly label prevalence](../reports/figures/label_prevalence.png)

Patient and hourly prevalence use different denominators. Treating hourly rows as independent patients would also give longer recordings more weight.

## Structural checks

The audit found zero unexpected headers, parse failures, malformed table dimensions, infinite values, missing or nonbinary labels, positive-to-negative label reversals, or interruptions in the recorded ICU-hour sequence. It also found no changing observed values in Age, Gender, or HospAdmTime within a record, invalid binary codes in Gender/Unit1/Unit2, simultaneously active Unit1 and Unit2, repeated filename identifiers, or byte-identical files.

These checks establish structural consistency. They do not establish clinical plausibility. For example, raw FiO2 ranges from **−50 to 4,000** and requires a unit and value-range review before use. The audit retains all recorded values and reports finite minima and maxima in `variable_summary.csv`.

## Recording starts and label timing

**8,793 records start after ICU hour 1**, but their recorded time sequences remain continuous. The rate is **36.87% in A** and **6.48% in B**. These records are valid; they simply cannot provide an admission-aligned first-day window. Source A includes starts as late as ICU hour 304, while B's latest start is hour 26.

The first observed row is already label-positive in **426 records**. Their earlier label history is unavailable. Across all 2,932 positive records, the positive portion contains **1–10 rows**, with median 10 and interquartile range 9–10. This is an observed recording pattern; the audit does not determine its cause.

The dataset documentation defines the label as positive beginning six hours before the challenge's sepsis onset. Consequently, the first positive label must not be presented as the onset itself. [PhysioNet label definition](https://physionet.org/content/challenge-2019/1.0.0/)

For temporal mining, **1,939 positive records** have at least 12 recorded hours before their first positive label: 1,196 from A and 743 from B. This count precedes control matching and measurement-coverage requirements and includes suitable delayed-start records.

## Missing measurements

Missingness differs by variable and source. Across all hours, missing fractions include HR 9.88%, temperature 66.16%, BUN 93.13%, lactate 97.33%, and direct bilirubin 99.81%. Sparse hourly laboratory entries do not necessarily mean that most patients lack that laboratory measurement entirely.

![Hourly missingness by source](../reports/figures/hourly_missingness.png)

For example, HCO3 appears at least once anywhere in **97.37% of A records** but only **2.08% of B records**. This difference is large enough to affect any pooled analysis that includes it.

The following table uses a different, explicitly restricted denominator: the **23,881 baseline-eligible records** with observed ICU hours 1–24 and no positive label in that window. It counts patients with at least one finite measurement during those 24 hours.

| Variable | Source A coverage | Source B coverage |
|---|---:|---:|
| Temperature | 99.6% | 99.9% |
| Diastolic blood pressure | 55.6% | 99.8% |
| HCO3 | 96.4% | 1.8% |
| Chloride | 96.4% | 7.8% |
| BUN | 97.0% | 90.7% |
| Lactate | 32.1% | 22.3% |

![First-day patient measurement coverage](../reports/figures/baseline_patient_coverage.png)

At the proposed 70% coverage threshold in both sources, the baseline pool suggests **16 candidate physiological variables**: HR, O2Sat, Temp, SBP, MAP, Resp, BUN, Calcium, Creatinine, Glucose, Magnesium, Potassium, Hct, Hgb, WBC, and Platelets. Final selection must be recalculated within discovery patients in the chosen analysis cohort. The coverage chart includes 665 baseline-complete records that lack later observation; these are excluded from the proposed shared analysis table.

## Proposed primary cohort

Use the first 24 ICU hours for features, exclude early positive labels, and require at least one later observed hour. This gives **23,216 records**, with **1,154 later-observed positives (4.97%)**. Later observation duration is not standardized.

| Sequential step | Excluded at this step | Records remaining |
|---|---:|---:|
| All parsed records | — | 40,336 |
| Invalid timing or labels | 0 | 40,336 |
| Recording begins after ICU hour 1 | 8,793 | 31,543 |
| Fewer than 24 recorded hours | 7,448 | 24,095 |
| Positive label by ICU hour 24 | 214 | 23,881 |
| No observation after hour 24 | 665 | 23,216 |

The sequence makes exclusions mutually exclusive. The 214 early-positive exclusions refer only to records that passed the preceding steps.

| Proposed analysis group | Source A | Source B | Total |
|---|---:|---:|---:|
| Eligible records | 9,769 | 13,447 | 23,216 |
| Positive label observed later | 594 | 560 | 1,154 |
| No later positive label observed | 9,175 | 12,887 | 22,062 |

Within this cohort, remaining recorded hours after hour 24 differ substantially:

| Later observed label group | A median and IQR | B median and IQR | Combined median and IQR |
|---|---:|---:|---:|
| Positive observed later | 56 (28–95) | 53 (27–99) | 55 (27–97) |
| No positive observed later | 19 (13–26) | 18 (13–25) | 19 (13–25) |

These differences limit interpretation of observed label frequencies. They are not fixed-horizon sepsis risks. Future recorded duration can describe this limitation but must not enter baseline clustering or rule antecedents.

## Alternative windows

Requiring complete recorded ICU hours 1–48 leaves **7,797 eligible records**, of which only **142** first become positive in hours 25–48. Another 781 become positive after hour 48 and are negative within that horizon. Because positive tails contain at most 10 rows, a record first positive in hours 25–38 cannot reach hour 48 in these local files. A complete 48-hour requirement would systematically exclude those cases. Keep this as a secondary population-and-endpoint sensitivity.

Using the first 24 **recorded** rows, including delayed starts, yields **30,380 baseline-eligible records**, including 1,563 later-observed positives. This is a potential sensitivity to admission-aligned exclusions, but its window starts at different ICU times. It includes records without later observation, which must be handled before label comparisons.

## Reproducible outputs

The [analysis guide](../ANALISE.md) gives the commands to reproduce the audit and downstream analyses.

| Output | Contents |
|---|---|
| [summary.json](../reports/audit/summary.json) | Counts, checks, candidate cohorts, timing summaries, versions, and input-manifest SHA256 |
| [variable_summary.csv](../reports/audit/variable_summary.csv) | All-hour missingness, patient coverage, and finite recorded-value summaries by source and label status |
| [first24_variable_coverage.csv](../reports/audit/first24_variable_coverage.csv) | First-day coverage in the 23,881-record baseline pool |
| [baseline24_followup48_variable_coverage.csv](../reports/audit/baseline24_followup48_variable_coverage.csv) | First-day coverage in the restricted 48-hour cohort |

The plots summarize counts by source and variable. The original audit reconciled the counts against local record-level outputs and checked 12 seeded files with an independent CSV reader. The [descriptive results](results.md) use the audited data.
