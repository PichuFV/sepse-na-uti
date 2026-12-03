# Cohort and feature preparation decisions

The primary table uses recorded ICU hours 1–24, requires a negative label throughout that baseline, and requires at least one later observed hour. Its outcome is a later positive label anywhere in the remaining available record. The cohort contains 23,216 patient records, including 1,154 with this outcome. The mutually exclusive exclusion flow is saved in `reports/cohorts/primary_cohort_flow.csv`.

## Global patient assignment

Every one of the 40,336 records receives one discovery or confirmation assignment in `reports/cohorts/patient_splits.csv`. The manifest contains `patient_id`, `source`, `ever_positive`, `primary_cohort`, and `split`. All downstream cohorts, including temporal cases and controls, must reuse this assignment.

The primary cohort is assigned first, stratifying on source A/B and later observed outcome. Remaining records are then assigned independently within source and ever-positive strata. This preserves primary assignments when nonprimary membership changes. Members are sorted by source and patient identifier. One NumPy `default_rng(42)` stream processes primary then nonprimary, source A then B, and outcome 0 then 1. Each stratum allocates `floor(0.30 * n + 0.5)` records to confirmation, rounding to the nearest integer with half-up ties. Small strata can therefore have no confirmation records. Assignment is by patient, never by hourly row.

An existing manifest must match regenerated content exactly. The script refuses to overwrite different membership. The split hash and counts are saved with the preprocessing metadata. Duplicate patient IDs must be resolved before assignment; the full audit found no duplicate IDs or byte-identical files.

## Baseline features

The raw feature archive contains one observed-value median and one measurement count for each of the original 34 physiological variables. Only ICU hours 1–24 contribute. An entirely unmeasured variable remains NaN, with a count of zero. No future measurement can change the baseline median. Age, recorded gender, ICU unit indicators, and remaining recorded hours are supplementary descriptors; none enters the main physiological matrix.

No raw values are clipped, rescaled between units, or replaced because they are zero or extreme. Literal `NaN` values remain missing during parsing. Median aggregation reduces the influence of isolated extremes but is not a substitute for a documented clinical cleaning rule. Coverage and distribution tables allow later interpretation of retained extreme patient medians.

## Discovery fitting

A physiological variable is eligible when at least 70% of discovery patients have any baseline measurement in each source separately. Pooled coverage alone cannot qualify a variable. Missing patient medians are imputed with the pooled discovery median of that feature. The discovery mean and population standard deviation (`ddof=0`) of the imputed medians define scaling. Features with zero discovery variation are dropped. Confirmation values cannot influence coverage selection, imputation, scaling, or cut points.

Association-rule tertiles use linear quantiles at one-third and two-thirds of observed discovery patient medians, excluding imputed values. The shared convention is lower `x <= edge1`, middle `edge1 < x <= edge2`, and upper `x > edge2`. Equal cut points can produce an empty middle category; no jitter is introduced. The five temporal variables have separate entries using the same observed discovery medians, including them even if a variable fails the main coverage threshold.

## Reproduction and checks

Run `python scripts/audit_data.py`, then `python scripts/prepare_data.py`. Run focused tests with `python -m unittest discover -s tests -p test_prepare_data.py -v`. The audit source hash must equal `15703baf9b00003e3bbbc814c7bd78e95f85761cc29a93ace4ae66b38d95c241`.

The tests cover the hour-24/hour-25 boundaries, delayed starts, absent baseline measurements, future measurement changes, primary-preserving global splits, exact 70% coverage, source-specific low coverage, zero discovery variation, immutable membership, and confirmation perturbation. Output checks verify patient counts, split disjointness, finite standardized matrices, measurement-count consistency, and discovery scaling. Archives contain numeric or Unicode arrays and load with `allow_pickle=False`.
