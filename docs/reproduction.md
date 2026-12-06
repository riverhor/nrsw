# Reproduce the study

| Starting material | Reader command or companion |
| --- | --- |
| Published table and browser curves | Run `python research_results/verify.py`. This checks all 252 operating points for four score arms, paired intervals and per-forgery detection changes. |
| Calibration and test scores, source groups and original fit assignments | Run the score reconstruction below. It computes all 336 fit-averaged ROC curves, AUROCs, target miss rates and recovered/lost detection weights for both additions. |
| Archived bootstrap scores, original calibration and source draws | Use the two inference companions below to recompute the matched full-score and released-detector comparisons. |
| Publisher images, field geometry and original split assignments | For the CrossVerify and IDSpace peak and classifier refits, follow `Standalone_peak_from_images.zip` and `Full_NRSW_from_images.zip`. For the two photographed MIDV-DM layouts, use the [original fit manifests and commands](../examples/midv-dm/README.md). |
| IDSpace specimen gallery | Follow the [gallery fitting instructions](../examples/idspace/README.md) to reproduce its own split and decisions. |

## Score reconstruction

Place `NRSW_paired_evidence.zip` and `Released_detector_score_replay.zip` from the companion deposit in one directory. The repository includes `research_results/peak_inputs.zip`, containing the 221 matching anonymous peak packets. The reconstruction checks both input manifests, derives the rates from per-document scores, and compares them numerically with the archived paired tables. Interval endpoints and adjusted p-values are read from their respective inference results. Reference NumPy is 2.4.4.

```console
python -m pip install numpy==2.4.4
python research_results/rebuild.py /path/to/archives --output rebuilt
python research_results/verify.py --root rebuilt
```

Each of the eight settings includes R alone, S alone, R + T and R + S. The receiver scores come from archived detector outputs on the same records. The replay uses source-balanced test weights, fit-specific genuine calibration, ties at ROC thresholds, and the published fold, support and layout averages. It yields estimates at 1%, 5% and 10% ROC false-positive rates. On CrossVerify, the first target can lie below the first nonzero empirical false-positive step.

## Paired inference

From the extracted `NRSW_paired_evidence.zip` directory, run `python experiment.py --workers 4` and then `python inference.py`. This reproduces the better-of-R-and-S intervals for all eight settings. The projection uses paired differences for both constituent scores, with simultaneous adjustment over receivers and the three FPR targets within each setting. The same archive includes the original detector-combination and per-forgery transition analyses.

For the released forensic receivers on full CrossVerify A, full B and IDSpace SVK, run `python paired_replay.py --workers 4` inside `Released_detector_score_replay.zip`. Its README identifies the original families and inputs for the other settings. The full reconstruction uses 2,048 bootstrap draws on the primary settings and 4,096 on additional collections. Dataset and training scopes are given in the [collection guide](datasets.md).

## Supporting comparisons

The companion materials retain the original scope of each study. Use their README commands from the extracted directory.

| Scientific comparison | Companion files |
| --- | --- |
| Adding S to existing sets of detectors | `NRSW_paired_evidence.zip`, `Additional_receiver_combinations.zip` |
| Tagged versus genuine-only evidence, matched diagonal estimator and covariance cross-terms | `Genuine_only_peak_replay.zip`, `Matched_metric_and_recipient_replay.zip`, `Matrix_component_replay.zip` |
| Standalone peaks, gains across tagged-forgery budgets, alternative genuine references and ridge settings | `Spectral_peak_score_replay.zip`, `Peak_addition_evidence.zip`, `Peak_sensitivity_replay.zip` |
| Omitted edits, acquisition, matched/common JPEG encoding and source-matched photographed edits | `IDSpace_edit_transfer_replay.zip`, `Peak_experiment_replay.zip`, `Additional_collection_scores.zip`, `Photographed_field_measurements.zip` |
| Thresholds chosen on a disjoint genuine group and their observed screening errors | `Disjoint_threshold_score_replay.zip` |

## Publishing the online demo

GitHub Pages serves the root of the `gh-pages` branch. For a release, verify the tagged checkout, then copy the contents of its `site/` directory to a fresh checkout of `gh-pages`. Inspect the diff and push a normal fast-forward commit using the publishing account. After the branch build completes, compare the deployed `index.html`, `study-data.js` and gallery scripts with the tagged assets, then exercise a sample in the public demo.
