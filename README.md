# Normal-Referenced Spectral Weighting for Few-Label Document Forgery Detection

[繁體中文](README.zh-TW.md) · [简体中文](README.zh-CN.md)

A few marked forgeries show which changes exceed the normal variation of the same field on genuine documents. NRSW estimates that variation per registered field and takes the strongest field score as its **spectral peak**. When the original photograph supplies enough exterior information, the standalone score **T** also incorporates calibrated JPEG evidence. The **NRSW score (S)** also uses document context and the available field classifiers. The study measures what happens to a fixed detector **R** when either score is added.

| Question | Where to start |
| --- | --- |
| How does detection change across the study settings? | Open [the local demo](site/index.html) and select a receiver, setting and ROC false-positive rate. Compare R, S, R + T and R + S on the same test documents. |
| Which field produced the peak in an individual document? | Open the sample gallery on the same page. Select one of 200 synthetic IDSpace cards to inspect its field evidence and screening decision. |
| Can I reproduce the results from scores or images? | Use the [study reproduction guide](docs/reproduction.md) for the original fits and the [IDSpace example](examples/idspace/README.md) for the separate gallery fit. |
| How do I apply it to my own registered layout? | See the [training guide](docs/training.md), [data formats](docs/data.md) and [dataset sources](docs/datasets.md). |

Across six collections, adding S lowered estimated misses in all 84 detector–setting pairs at both 5% and 10% ROC false-positive rates. Adding T lowered them in 83/84 and 84/84 pairs, respectively. At 5%, simultaneous intervals favored combining R and S over the better single score in five pairs, favored the single score in 19 and included zero in 60. [Paired results and uncertainty](docs/results.md)

## Run the demo and check the results

From the repository root, run the commands below and open the local address printed by the server. The study curves and 200 gallery examples also work by opening `site/index.html` directly. In the gallery, the equal-weight NRSW score and the maximum control each have their own genuine-calibrated thresholds. To score an image on your computer with the supplied fit, follow [local inference](examples/idspace/README.md#score-a-gallery-image-locally). The same model can serve the hosted gallery. [Space setup](deploy/space/README.md)

```console
python research_results/verify.py
python -m http.server 8000 --bind 127.0.0.1 --directory site
```

## Train and score documents

Use Python 3.11 or later. For raw images, install the PyTorch and torchvision builds for your device, then install the vision dependencies.

```console
python -m pip install ".[vision]"
nrsw fit-images --manifest roles.jsonl --layout layout.json --output runs/card --fpr 0.05 --device cuda --allow-download
nrsw predict-image --image card.jpg --layout layout.json --model runs/card/model --calibration runs/card/cuts.json --fpr 0.05 --device cuda --allow-download
```

To test a peak with your own detector using precomputed features, arrange the genuine and tagged training fields as arrays of shape (documents, ordered fields, features). Each row of the boolean tag mask marks the candidate fields on one training forgery. Use genuine calibration documents separate from those used for fitting.

```python
import numpy as np
from nrsw import combine_scores, fit_peak, score_peak

estimator = fit_peak(genuine_fields, forged_fields, candidate_mask)
cal_peak = score_peak(estimator, calibration_fields, complete=cal_complete)
test_peak = score_peak(estimator, test_fields, complete=test_complete)
combined = combine_scores(np.column_stack((cal_receiver, cal_peak)),
                          np.column_stack((test_receiver, test_peak)))
```

The package also fits the NRSW document and field classifiers. To inspect an individual decision, use `nrsw predict --trace field-evidence.json` with a fitted model, a calibration file and a feature file. For the command-line equivalents of the standalone operations, run `nrsw peak --help` and `nrsw combine --help`.
