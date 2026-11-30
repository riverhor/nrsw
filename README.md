# NRSW document forgery detector

[繁體中文](README.zh-TW.md) · [简体中文](README.zh-CN.md)

NRSW scores documents from a registered layout using genuine references and a small set of forgeries with suspected fields marked. It fits a document classifier from genuine-referenced spectral evidence and averages its scaled score with up to two field-family scores. Each field family contributes its highest available scaled field score. Each eligible field can have a MobileNet descriptor classifier and a native-resolution pixel classifier. Independent genuine calibration documents set the cutoff for the combined score.

Open the [online sample gallery](https://riverhor.github.io/nrsw/) to inspect scores, field measurements and decisions for 100 genuine and 100 altered synthetic identity cards. The score selector switches between equal-weight averaging and the maximum control, each with its own genuine-calibrated thresholds. This choice is also available for images you upload. For offline use, open `site/index.html` from your local copy. The [IDSpace example](examples/idspace/README.md) fits and evaluates a detector from the publisher's raw images in two commands. The [research results](docs/results.md) document the study's held-out comparisons and provide the numerical estimates. To run a compatible upload service, see the [Space instructions](deploy/space/README.md).

## Train and score a new layout

Install Python 3.11 or later. For image extraction, install the PyTorch and torchvision builds for your device, then install this package with its vision dependencies.

```console
python -m pip install ".[vision]"
nrsw fit-images --manifest roles.jsonl --layout layout.json --output runs/card --fpr 0.05 --device cuda --allow-download
nrsw predict-image --image card.jpg --layout layout.json --model runs/card/model --calibration runs/card/cuts.json --fpr 0.05 --device cuda --allow-download
```

The manifest identifies related images, genuine reference and calibration groups, and the candidate fields on training forgeries. A signed field classifier needs at least two available forgeries tagged at that field. The pixel branch also needs usable native crops. Inference uses the image and layout alone. See the [training guide](docs/training.md), [file formats](docs/data.md) and [dataset sources](docs/datasets.md).

## Use precomputed features

```python
from nrsw import calibrate, fit, load_feature_dataset, predict, save_model

data = load_feature_dataset("features.npz")
model = fit(data)
cuts = calibrate(model, data, fprs=("0.05",))
decisions = predict(model, data, cuts, fpr="0.05")
save_model(model, "runs/card/model")
```

Each image needs global and registered-field descriptors, native pixel measurements and their availability masks. To inspect the document branch's weights and evidence for each available field, use `nrsw predict --trace field-evidence.json` with a fitted model and feature file. NRSW gives the document, MobileNet field and native-pixel field scores equal weight when all three are available. When a field family is unavailable, it averages the scores that remain. Positive detections have a score strictly above the cutoff.

Saved checkpoints use the schema `nrsw.field-classifier-model.v2`. To move from an earlier checkpoint, fit the current detector and calibrate its thresholds using the original training and genuine calibration data.
