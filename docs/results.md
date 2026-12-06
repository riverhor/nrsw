# What does the spectral evidence add?

The study holds the receiving detector **R** fixed and fits NRSW with 15 field-tagged forgeries per fit. **T** denotes the standalone spectral peak and **S** the NRSW score. Both additions average two scores after standardizing each on the same held-out genuine calibration documents. A comparison with S alone tests whether a detector also adds useful information to NRSW.

| ROC false-positive rate | Lower estimated miss rate with R + T than with R | Lower estimated miss rate with R + S than with R |
| ---: | ---: | ---: |
| 1% | 81/84 | 84/84 |
| 5% | 83/84 | 84/84 |
| 10% | 84/84 | 84/84 |

The 84 pairs combine ten fixed detectors in each of four CrossVerify and IDSpace settings with eleven in each of four additional collections: IDNet, completion certificates, FantasyID and MIDV-DM. All eight settings include PSCC-Net, MVSS-Net and TruFor. The registry-card subset and the full CrossVerify B setting overlap. In the additional collections, the reported setting averages over the tested layouts or templates.

At 5% ROC FPR the median relative reduction in the receiver’s miss rate was 58.60% with T and 76.27% with S. The peak-only exception was TruFor on FantasyID, where the estimated miss rate rose from 0.95% to 1.05%. With S added, that rate was 0.83%. These are point estimates. Uncertainty for each comparison is available in the [paired data](../research_results/paired_rates.csv).

## Comparing the combination with each constituent

For each setting, compare R + S with the lower of the two individual miss rates at the same false-positive rate after averaging over fits. At 5%, R + S had the lower estimate in 17 pairs, tied in one and had a higher estimate in 66. The paired simultaneous 95% intervals favored the combination in five, favored the better single score in 19 and included zero in 60.

| Setting, DINOv2 patch distance, 5% ROC FPR | R | S | R + T | R + S | Reduction versus better of R and S, pp [95% simultaneous interval] |
| --- | ---: | ---: | ---: | ---: | ---: |
| CrossVerify A | 33.39% | 9.80% | 29.73% | 2.78% | 7.03 [2.78, 11.27] |
| IDSpace SVK | 93.83% | 10.92% | 12.20% | 15.04% | −4.12 [−5.61, −2.63] |

The combination reduces misses relative to R in both settings. On CrossVerify A, R also helps S to recover detections. On IDSpace, averaging the weak patch-distance score with S introduces more misses than it recovers relative to S. The [paired detection changes](../research_results/detection_changes.csv) quantify recovered and newly missed forgery weight at each ROC target. Positive net change means fewer misses.

When the receiver already combined two or more detectors, adding S lowered estimated misses at 5% FPR in each of the 292 original sets. The simultaneous intervals favored addition in 207 sets. These sets reuse the same detectors and held-out documents. [Supporting comparisons](reproduction.md#supporting-comparisons)

The [interactive demo](../site/index.html) draws fit-averaged ROC curves and marks the exact operating points. AUROC uses all original ROC vertices. The gallery illustrates a separate IDSpace fit at a genuine-calibrated cutoff. [Study reproduction](reproduction.md)
