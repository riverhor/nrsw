# Paired detector results

The primary question is how the same receiver performs with and without evidence from a few field-tagged forgeries. Let **R** denote the fixed receiver, **T** the maximum genuine-referenced field score and **S** the NRSW classifier score. For each fit, the receiver and the added component are standardized separately on the same genuine calibration documents, using their means and population standard deviations. The combination averages those two standardized scores. RQ1 adds S. RQ2 adds T and tests how the spectral estimator produces it. RQ3 examines editing and capture conditions.

## Individual receivers

Tables 7 and 10 in the manuscript compare seven primary receivers in each of four settings. PSCC-Net and MVSS-Net contribute four released-model pairs each. TruFor contributes one on the CrossVerify B subset. The B subset and full B share source records.

| ROC false-positive rate | Pairs with fewer estimated misses after adding T | Pairs with fewer estimated misses after adding S |
| ---: | ---: | ---: |
| 1% | 35/37 | 37/37 |
| 5% | 37/37 | 37/37 |
| 10% | 37/37 | 37/37 |

At 5% ROC FPR, the median relative reduction in the receiver’s miss rate across 37 pairs was **50.91% with T** and **78.87% with S**. For example, DINOv2 patch distance on full CrossVerify A missed 33.39% before addition, 29.73% with T and 2.78% with S. On IDSpace SVK the corresponding rates were 93.83%, 12.20% and 15.04%. Percentage-point changes are the arithmetic difference between the two rates. Relative reductions divide this change by the original rate.

Within-setting simultaneous 95% intervals had positive lower bounds for 23 of 28 primary comparisons with T and 26 of 28 with S at 5% ROC FPR. All nine released-model comparisons had positive lower bounds for both additions. These counts compare with R. A comparison against the better of R and T answers a different question (Table 11). Full CrossVerify A also illustrates the 1% exceptions for T with DINOv2 patch distance and IDEAL. The 1% CrossVerify rates use interpolation within fits.

## Evidence and operating conditions

- The seven primary receivers make 28 comparisons. Table 12 partitions the change after adding T into gained and lost detection weight on the same held-out forgeries. Both quantities can be positive even when the overall miss rate falls.
- RQ1 also considers 292 sets of two or more receivers in the original rosters. Supplementary Section S2 compares additional sets on the full CrossVerify layouts. These combinations reuse receivers and records.
- RQ2 compares the spectral peak with a diagonal estimator on the same genuine references and tagged fields. Table 9 distinguishes cross-coordinate information in the editing contrast from that in the genuine reference metric.
- RQ3 includes IDNet and completion-certificate layouts and paired captures from FantasyID and MIDV-DM. Small character replacements on MIDV-DM frequently leave the highest-scoring field elsewhere on the card. The manuscript reports these results separately from the 37 primary and released-model pairs.

## Use the data

[Paired ROC rates and simultaneous intervals](../research_results/paired_rates.csv) · [Gained and lost detection weight](../research_results/detection_changes.csv) · [Reproduction instructions](reproduction.md)

The gallery demonstrates screening with a cutoff set on genuine documents. The study display evaluates ROC coordinates across fits. Its AUROC uses all original ROC vertices, the interactive line is sampled more densely at low FPR, and its markers use the exact calculated operating points.
