# Reproduce the example detector

This split fits the Slovak identity-card detector in the gallery. It contains 50 genuine references, 225 additional genuine training images, 15 tagged training forgeries, 500 separate genuine calibration images and 96 held-out test images. The 200 illustrated gallery images are scored with this same fitted detector. The fixed demonstration split represents one fit.

From the repository root, install the vision dependencies and prepare the image files. By default, the first command downloads the two official Slovak archives from the [pinned IDSpace dataset](https://huggingface.co/datasets/cactuslab/IDSpace/tree/a3de23b950d55a39fbd36cfaee16bd260c4d457d). They total about 6.2 GB. To reuse local copies, append `--archives path/to/archives` or `--images path/to/extracted/images`.

```console
python examples/idspace/prepare.py --work data/card
nrsw fit-images --manifest data/card/roles.jsonl --layout data/card/layout.json --output runs/card --historical-mean examples/idspace/coordinate_mean.npy --fpr 0.01 0.05 0.10 --device cuda --precision fp16 --allow-download
```

The second command measures raw images, fits all eligible document and field classifiers, calibrates the combined score and writes the held-out evaluation. The saved mean fixes the coordinate system used for this fitted demonstration. A new user layout can use its own genuine reference mean.

| Target false-positive rate | False positives / 48 genuine | Misses / 48 forgeries |
| --- | --- | --- |
| 1% | 0 | 18 |
| 5% | 6 | 12 |
| 10% | 7 | 11 |

The table uses the fixed cutoffs calibrated for this split. The observed false-positive rate can differ from its target. Encoder implementation and precision affect exact scores. The [Space requirements](../../deploy/space/requirements.txt) identify the vision library versions used to extract the features.
