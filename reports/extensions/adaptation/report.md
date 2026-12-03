# Adjusting the cutoff after hospital transfer

For each cross-hospital combined model, we froze the source-trained weights and preprocessing. We evaluated the same destination confirmation scores twice. One cutoff came from source validation and the other from labeled destination validation, using the same maximum-sensitivity rule at a ceiling of 20 false-positive hours per 1,000 negative hours. Destination validation and confirmation contain disjoint patient records.

| Training → destination | Cutoff chosen in | Events caught | False-positive hours per 1,000 negative hours | Average precision |
|---|---|---:|---:|---:|
| A → B | A | 14/297 | 5.54 | 0.0194 |
| A → B | B | 36/297 | 13.74 | 0.0194 |
| B → A | B | 4/490 | 0.52 | 0.0246 |
| B → A | A | 70/490 | 19.17 | 0.0246 |

The original cutoffs produced many fewer flags in the other hospital. Local threshold selection recovered detections at higher realized alert burdens. It left ranking unchanged. Models trained at the destination achieved AP of 0.0283 on B and 0.0457 on A with the same combined features. The destination-adjusted procedure requires labeled examples from that hospital.

Run `python scripts/extension_adaptation.py` after `python scripts/extension_transfer.py`. [Exact operating points](results.json) and [all source-transfer models](../transfer/report.md) accompany the comparison.
