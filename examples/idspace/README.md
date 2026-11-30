# Reproduce the example detector

This split trains a Slovak identity-card detector using the gallery's training and evaluation records. It contains 50 genuine references, 225 additional genuine training images, 15 tagged training forgeries, 500 separate genuine calibration images and 96 held-out test images. The fixed demonstration split represents one fit of the current equal-weight detector.

From the repository root, install the vision dependencies and prepare the image files. By default, the first command downloads the two official Slovak archives from the [pinned IDSpace dataset](https://huggingface.co/datasets/cactuslab/IDSpace/tree/a3de23b950d55a39fbd36cfaee16bd260c4d457d). They total about 6.2 GB. To reuse local copies, append `--archives path/to/archives` or `--images path/to/extracted/images`.

```console
python examples/idspace/prepare.py --work data/card
nrsw fit-images --manifest data/card/roles.jsonl --layout data/card/layout.json --output runs/card --historical-mean examples/idspace/coordinate_mean.npy --fpr 0.01 0.05 0.10 --device cuda --precision fp16 --allow-download
```

The second command measures raw images, fits all eligible document and field classifiers, calibrates the combined score and writes the held-out evaluation. The saved mean fixes the coordinate system used for this fitted demonstration. A new user layout can use its own genuine reference mean.

The table shows the equal-weight detector's errors on the 48 genuine and 48 forged test images. Thresholds were calibrated on the 500 separate genuine images. Inspect `runs/card/evaluation.json` for your run's counts.

| Nominal false-positive rate | False positives / 48 genuine | Misses / 48 forgeries |
| ---: | ---: | ---: |
| 1% | 0 | 17 |
| 5% | 6 | 11 |
| 10% | 8 | 9 |

The specimen illustrated in the paper has a forgery score of 53.07, above the 1% nominal threshold of 4.45.

Encoder implementation and precision can affect exact scores. The [Space requirements](../../deploy/space/requirements.txt) identify the vision library versions used to extract features.
