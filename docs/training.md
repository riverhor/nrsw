# Train and use a layout detector

Use Python 3.11 or newer in a virtual environment. Install the [PyTorch and torchvision builds for your device](https://pytorch.org/get-started/locally/), then run these commands from the repository root.

```console
python -m pip install ".[vision]"
nrsw --version
```

The first image run can download the pinned encoder weights with `--allow-download`. Use the same weights, device, precision, batch settings and geometry for training and prediction. The commands below use locally cached CUDA weights. On CPU use `--device cpu --precision fp32` and the full-precision Stable Diffusion weights.

For photographs with original-coordinate document corners, see [the raw photographed-document workflow](../examples/midv-dm/README.md). It fits the conditional field measurements and reproduces the source assignments of the photographed-document study.

## Prepare your images

Prepare one layout at a time. In the [image manifest](data.md#image-manifest), use `label: 0` for genuine images and `label: 1` for forgeries. Give related images the same `group` and merge groups linked by a donor document. For each forgery eligible for training, mark one or two fields that may have been edited, such as `surname` or `given_name`. Test images need genuine or forged labels. To score a new image, supply the image and its layout.

If the manifest has no role assignments, use `prepare` to split it by group. This example uses the IDSpace training counts and 64 independent genuine calibration groups for a 5% false-positive rate target. Reserve groups with genuine images and forgeries to measure both false positives and misses.

```console
nrsw prepare --input data/all.jsonl --output data/roles.jsonl --anchors 50 --bank 225 --support 15 --calibration 64 --seed 2026
```

Check the [role assignments](data.md#image-manifest) before extracting features. Each training fold needs at least two genuine anchors and one annotated forgery with all fields available. Training also needs at least two `bank` images with all fields available. Error rates can vary substantially with datasets this small.

Create `data/layout.json` with the field names in order. Mark the field corners on at least two distinct genuine training references after correcting their orientation. If the images already align at the pixel level, use `aligned` mode with fixed coordinates. See the [layout examples](data.md#layout-and-genuine-references).

## Fit, evaluate and predict

Choose a new output directory. `fit-images` extracts features, fits NRSW and sets thresholds from the genuine calibration images. If the manifest includes held-out genuine and forged images and calibration supplies a finite threshold, it also reports test errors.

```console
nrsw fit-images --manifest data/roles.jsonl --layout data/layout.json --output runs/card --fpr 0.05 --device cuda --precision fp16 --sd-snapshot weights/sd15 --mobile-weights weights/mobilenet_v3_small-047dcff4.pth
nrsw predict-image --image data/query.png --layout data/layout.json --model runs/card/model --calibration runs/card/cuts.json --fpr 0.05 --output runs/card/prediction.json --device cuda --precision fp16 --sd-snapshot weights/sd15 --mobile-weights weights/mobilenet_v3_small-047dcff4.pth
```

- `features.npz` and `features.metadata.json` record the extracted features, extraction settings and field availability.
- Keep the entire `model/` directory and `cuts.json` together. Scores strictly above the selected threshold flag the document for review. Fit and calibrate a current checkpoint when migrating from an earlier scoring rule.
- Each eligible field needs enough tagged training forgeries and genuine variation to fit its field classifier. NRSW averages the scaled document score and the strongest available field score from each available field family. An unavailable field family contributes no score or weight. If no field classifier can be fitted for the layout or the genuine document scores have zero spread, the detector uses the refitted document score and calibrates that score on independent genuine images.
- `evaluation.json` gives each source group equal weight within each class when computing the false-positive rate (FPR) and false-negative rate (FNR). `FP`, `FN`, `TP` and `TN` count images.
- At the default `--delta 0.05`, calibrating thresholds for 1%, 5% and 10% FPR requires at least 299, 59 and 29 independent genuine groups, respectively. `UNAVAILABLE_NO_FINITE_RANK` means the chosen target needs more genuine calibration groups. To inspect scores alone, run `predict` on a feature file without `--calibration`.

To reuse features, run `nrsw extract`, `nrsw train`, `nrsw calibrate`, `nrsw evaluate` and `nrsw predict` separately. Each command accepts `--help`. To score several queries at once, pass an `inference` manifest to `extract --manifest`, then score the resulting file with `predict --features`. The [feature file format](data.md#feature-files) also accepts features you compute yourself.

## Interpreting a local field score

A value of one means the field energy equals the scale fitted from the genuine reference documents. The field scale and the positive spectral directions are estimated jointly. The probability of exceeding a given score on a new genuine document requires independent calibration. Calibrating the maximum on genuine documents preserves dependence among fields within a document.
