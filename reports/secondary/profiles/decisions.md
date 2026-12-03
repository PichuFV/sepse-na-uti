# Secondary profile analyses: decisions fixed before fitting

These exploratory analyses preserve the primary cohort, fitted results, and the global patient split. All models are fitted in discovery; confirmation is assigned by frozen parameters. No outcome, confirmation distribution, or confirmation metric selects features or k.

## Extended representation

Keep the 16 original selected physiological medians as candidates and add interquartile range and ordinary least squares slope for HR, O2Sat, Temp, MAP and Resp. All observations come from recorded ICU hours 1–24. IQR uses NumPy linear Q75 minus Q25 and needs at least three finite observations. Slope uses actual observed ICU hours, needs at least three distinct observed times, and has units per hour. No interpolation, forward filling, clipping, winsorization, or clinical thresholding is applied. Sparse summaries remain NaN. Counts of original observed measurements are retained. The three-observation rule is a documented routine implementation decision, not an outcome-tuned choice. Candidate features require at least 70% availability in each discovery source; pooled discovery median imputation and mean/SD scaling (ddof=0) follow, dropping zero variance. Subsamples refit all preprocessing and PCA.

## Expanded unsupervised cohort

Add only the 665 records that satisfy the full first-day baseline and stop at ICU hour 24. These have no later observation: their future outcome is UNKNOWN (NaN), never relabeled negative. Use all 34 physiological median candidates and independently reapply 70% discovery coverage per source. Existing global discovery/confirmation assignments are reused for every patient. Physiological/source descriptions can include all 23,881; positive fractions and their bootstrap intervals include only the 23,216 patients with eligible known future outcomes. Report missing outcome counts in every cluster. Compare assignments with the primary analysis only on common IDs within the same split.

## Shared fitting and comparison

PCA retains at least 80% discovery variance. K-means considers k=2..6 with 20 initializations each, seed 42. Thirty independently seeded 80% discovery subsamples refit coverage, imputation, scaling, PCA and every candidate model. Select k by equal mean rank of discovery silhouette (fixed random sample up to 5,000 patients), median subsample ARI, and smallest-cluster fraction; lower k breaks exact rank ties. Confirmation silhouette uses the full confirmation subset and is descriptive only. Report source ARI and within-source/common-patient ARI to the primary assignments. Profile contrasts select the three largest standardized discovery median ranges and use exploratory 1,000-resample patient bootstrap intervals, without multiplicity correction. These reused data provide sensitivity evidence, not new hospital validation or predictive accuracy.

## Reproducibility

Extraction caches retain raw medians, additional summaries, counts, IDs and frozen splits. Input file hashes and the audited raw manifest identify provenance. Engine checkpoints use a signature over input arrays, engine/numerics code, parameters and numerical-library versions. Checkpoint reuse cannot cross signatures. The explanatory HR record is the first sorted discovery patient with at least three observed first-day HR values; selection never inspects outcomes.

Preprocessing comparisons retain exact numerical differences in CSV. A difference is classified as substantive only when its absolute magnitude exceeds 1e-12 plus 1e-10 times the absolute primary parameter. Smaller differences can result from floating-point reduction order when the feature matrix layout changes. This reporting tolerance does not alter fitted values, distances, model selection, or assignments.
