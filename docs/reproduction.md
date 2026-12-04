# Reproduce the study

The standalone spectral peak (T) and the NRSW classifier score (S) are separate inputs to the additions in Tables 10 and 7, respectively. Both comparisons keep the existing receiver R fixed. The following entry points reproduce different stages of the study.

| Start with | Output | Entry point |
| --- | --- | --- |
| Aggregate CSV and browser data supplied with this repository | Check each displayed FNR, the ROC targets, interval counts, headline relative reductions and detection-weight changes | `python research_results/verify.py` |
| Archived genuine calibration and held-out scores | Reconstruct R, R+T and R+S ROC curves for all 37 pairs and the three FPR targets. Recompute changes in detection weight (Table 12). Attach the archived statistical tests. | `python research_results/rebuild.py /path/to/archives --output rebuilt` |
| Archived scores, support assignments and paired bootstrap draws | Recompute within-setting simultaneous intervals and adjusted tests from the same fits | Commands below |
| Publisher images, original field tags and split manifests | Refit the spectral and diagonal peak estimators, then compare each fit’s calibration and test scores with its archived scores | `Standalone_peak_from_images.zip` in the companion study materials |
| Publisher images and original classifier fit roles | Refit the document and field classifiers and check their equal-weight NRSW score on the CrossVerify B subset, full A, full B and the 24 IDSpace SVK fits | `Full_NRSW_from_images.zip` in the companion study materials |
| IDSpace gallery split and publisher images | Fit the gallery detector, calibrate its thresholds and evaluate its own held-out records | [Gallery training and evaluation](../examples/idspace/README.md) |

## Numerical reconstruction

Use Python 3.11 or later with NumPy. The reference score replay uses NumPy 2.4.4. Keep the companion ZIPs intact in a common directory. The aggregate and browser-data build reads `Full_NRSW_score_replay.zip` and `Paired_score_tests.zip` and checks their digests before using them. The latter supplies the published inference annotations.

```console
python -m pip install numpy==2.4.4
python research_results/rebuild.py /path/to/archives --output rebuilt
python research_results/verify.py --root rebuilt
```

The first command below runs inside an extracted copy of `Full_NRSW_score_replay.zip`. It checks receiver and addition intervals at 1%, 5% and 10% ROC FPR. The second command runs inside the `statistics` directory extracted from `Paired_score_tests.zip`. The archive directory must also contain `Spectral_peak_score_replay.zip`.

```console
python -B run.py --output /path/to/full-score-check --workers 4 --include-peak-intervals
python -B replay_tests.py /path/to/archives /path/to/full-score-check /path/to/test-check --workers 4
```

The published ROC curves average fit-specific, source-balanced curves by the held-out forged-source counts. At tied scores the ROC interpolation assigns a common fractional detection weight. The two inputs to score addition use genuine calibration means and population standard deviations within each fit. Images, support fits and settings that share sources remain paired in the reported comparisons.

## Raw-image reconstruction

The raw-image archive specifies the upstream image revisions, publisher checksums, original fit roles, field geometry, frozen visual weights, environment and reader commands. Use each layout’s original train, genuine calibration and test assignments. Recomputed raw-image scores may differ at floating-point precision across hardware. The archive checks those scores against the companion score arrays.

For the NRSW score S, use the original classifier roles in `Full_NRSW_from_images.zip`. The reader covers 3 CrossVerify subset fits, 36 fits per full CrossVerify layout and 24 IDSpace SVK fits. The SVK image command includes measurement and fitting, while `idspace-fit --measurements` starts from checksum-verified measurements.

The fixed detectors supplying R are archived in the score-addition experiment. Replaying their outputs reconstructs their contribution to the comparisons. An individual prediction from the gallery uses the gallery’s fitted classifier and its own calibration cutoff.
