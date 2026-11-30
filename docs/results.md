# Research results

NRSW estimates a spectral peak that measures the largest field departure on a genuine-reference scale. Its document classifier uses the peak with the ordered field descriptors, the evidence-weighted field summary and whole-image features. The final forgery score averages the scaled document score and the available field-family scores. Each field family contributes its highest available scaled field score. Genuine calibration documents set the screening cutoff.

## Contribution of the peak

On the original 16,210 IDSpace test images, replacing only the diagonal peak with the spectral peak reduced misses by 12.03, 7.66 and 5.46 percentage points at ROC false-positive-rate targets of 1%, 5% and 10%. Replacing only the weights reduced misses by 4.47, 3.14 and 2.27 points. Switching to spectral weights when the spectral peak was already in use reduced misses by a further 0.56, 0.34 and 0.21 points.

The peak-only substitution had a positive reduction in all 27 comparisons across the original images, a common quality-85 JPEG refit and that re-encoding evaluated with the original fits. These comparisons covered three score rules and three ROC targets. Reductions ranged from 3.07 to 28.97 percentage points, with all paired pointwise 95% intervals above zero. The reduction from replacing the peak exceeded that from replacing the weights alone in each comparison.

## Adding the full score to other detectors

Within each fit, the scores from each detector were standardized on the same genuine calibration documents, then averaged. The comparison added the final NRSW forgery score to unchanged partner scores on the same test records.

| ROC FPR target | Pairs with lower observed miss rate | Reduction range (percentage points) | Positive simultaneous 95% intervals |
| ---: | ---: | ---: | ---: |
| 1% | 330/330 | 1.56–90.00 | 263 |
| 5% | 330/330 | 2.19–95.00 | 235 |
| 10% | 330/330 | 2.03–85.00 | 228 |

The two label-budget cohorts each contributed 127 fixed partner sets, the two full CrossVerify layouts each contributed 31, and each of two SIDTD frame extractions contributed seven. Each evaluation setting defines a separate family of simultaneous intervals. The paired bootstrap conditions on the fitted models and the training and calibration selections.

## Screening and score rules

| Evaluation | Equal-weight NRSW | Maximum control | Document-only control |
| --- | ---: | ---: | ---: |
| CrossVerify full layout A | 9.80 | 9.79 | 57.28 |
| CrossVerify full layout B | 18.06 | 18.32 | 24.10 |
| CrossVerify registry-card subset | 20.19 | 19.56 | 25.04 |
| IDSpace combined, 28,326 images | 11.30 | 14.75 | 8.25 |
| SIDTD, common input dimensions | 0.00 | 3.33 | 0.00 |

Cells give miss rates (%) at the 5% ROC FPR target. Held-out operating points at independent genuine thresholds are given separately. CrossVerify estimates at 1% ROC FPR are interpolated below the first positive FPR step. SIDTD uses physical captures of mock cards, with measurable class-related differences in capture conditions.

## Download and check the estimates

All files contain aggregate data. Percentage points are indicated by `_pp`, and percentage values by `_pct`. Blank operating-point cells indicate an unavailable estimate. In SIDTD, `maximum_of_20` denotes a descriptive cutoff at the highest score of 20 genuine recordings.

| Data | Contents |
| --- | --- |
| [Peak substitution](../research_results/peak_substitution.csv) | 27 controlled comparisons and two paired contrasts per row |
| [Full spectral estimator](../research_results/full_spectral_estimator.csv) | Full-test contrasts and regularization sensitivity |
| [Paired score addition](../research_results/paired_score_addition.csv) | 330 partner sets at three targets and all three rules, with pointwise and simultaneous intervals |
| [Partner ROC rates](../research_results/partner_combination_roc_rates.csv) and [calibrated rates](../research_results/partner_combination_calibrated_rates.csv) | Absolute miss rates and calibrated operating points |
| [Held-out rates](../research_results/held_out_rates.csv) and [label budgets](../research_results/training_budget_rates.csv) | Absolute rates and pointwise intervals by cohort, method and budget |
| [JPEG controls](../research_results/jpeg_control_rates.csv) | Original images, additional encoding and refitting, and additional encoding with the original fits and thresholds |
| [Field recovery](../research_results/field_recovery.csv) | Summed interpolated miss contributions and mean rates from 384 dependent contexts |

Run `python research_results/verify.py` from the repository root to check the paired reductions against the released ROC rates and summarize the reported totals. This check uses the saved intervals. Re-estimating those intervals requires the original score and resampling data. See [dataset sources and archived training packages](datasets.md) for fitting and evaluation materials.
