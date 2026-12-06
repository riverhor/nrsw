# MIDV-DM photographed-document fits

The released manifests cover both Albanian and Estonian mock IDs, five source-disjoint folds and three support draws per fold. Each fit uses 30 genuine anchors, 15 other genuine training documents, 15 tagged training forgeries, 20 genuine calibration photographs, and genuine/edited views of 20 held-out documents. The calibration and test scores are calculated on the original rows in this order. The package stores geometry, split assignments, candidate field tags and publisher image checksums. Obtain the photograph files from the [MIDV-DM release](https://zenodo.org/records/18861850).

Install the package with its vision dependencies and the pinned visual weights as described in the [training guide](../../docs/training.md). Run from the repository root, with `/data/MIDV-DM` pointing to the directory containing `images/authentic` and `images/copy_move`.

```console
python examples/midv-dm/prepare_fit.py --images /data/MIDV-DM --layout alb_id --fold 0 --draw 0 --output runs/alb-0-0
nrsw extract-photographs --layout runs/alb-0-0/layout.json --manifest runs/alb-0-0/manifest.json --output runs/alb-0-0/features --device cuda --precision fp16 --allow-download
nrsw fit-photographs --features runs/alb-0-0/features --historical-mean examples/midv-dm/coordinate_mean.npy --output runs/alb-0-0/scores.json
```

Use `est_id` for the Estonian layout. The split manifest validates each original image against its SHA-256 checksum. The encoder takes the genuine reference field geometry supplied for that fold. The extraction output retains independent RGB and JPEG field descriptors, 33 native measurements across three families, and the seven original pixel measurements. The study supplies its historical whole-image coordinate mean.

The training command fixes the measurement route using exterior support from the training documents. For enrolled fits, it chooses the peak weight using three role-balanced, source-disjoint inner folds. Normal-rank transforms, spectral operators and classifiers are refitted within each inner fold. The outer fit uses its original training records, and the independent genuine calibration group scales the held-out branch and peak scores. Each query needs sufficient exterior samples, texture and a measurable quantization step to contribute JPEG evidence.

The JSON contains the standalone peak `T`, NRSW score `S`, branch mean and native peak for each calibration and test document. Use the scores directly or combine them with a separate fixed receiver after standardizing each component on the calibration documents. The [published score reader](../../docs/reproduction.md) reproduces comparisons with all eleven MIDV-DM receivers.

## Refit both layouts and verify all scores

The batch entry point extracts each of the 400 original views once, then restores the original field geometry, training labels and source roles of each fit. Each of the 30 fits independently estimates its rank transforms, classifiers, peak weight and calibration.

```console
python examples/midv-dm/reproduce.py --images /data/MIDV-DM --output runs/midv --device cuda --precision fp16 --allow-download
python examples/midv-dm/check_scores.py --fits runs/midv --archives /path/to/archives
```

The check compares both scores for all 1,800 calibration and evaluation rows across fits. It also compares the recomputed additions to all eleven fixed detectors at 1%, 5% and 10% ROC FPR. The receiving detectors use their archived predictions.
