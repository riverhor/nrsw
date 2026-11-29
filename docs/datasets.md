# Dataset sources

| Dataset | Material | Source |
| --- | --- | --- |
| CrossVerify | Generated identity documents and registry cards | [Versioned publisher record and checksums](https://doi.org/10.5281/zenodo.23136723) |
| IDSpace | Generated Slovak identity cards and simulated scans | [Pinned dataset](https://huggingface.co/datasets/cactuslab/IDSpace/tree/a3de23b950d55a39fbd36cfaee16bd260c4d457d) · [Research paper](https://arxiv.org/abs/2609.03052) |
| SIDTD | Physical captures of mock identity documents | [Dataset paper and access information](https://doi.org/10.1038/s41597-024-04160-9) |

Use the publisher's license and cite the source when redistributing images. The model can also be fitted to other registered layouts using your own reference images and annotations.

## Reproduce a paper result

Choose the research archive for the population you want to test. Extract it into its own directory and install its `requirements.txt`. These commands refit the classifiers, set thresholds on genuine calibration documents and evaluate the held-out documents.

| Evaluation | Research archive | Train from the supplied measurements |
| --- | --- | --- |
| CrossVerify registry card, 284 test images from 71 records | `Document_detector_training.zip` | `python reproduce.py crossverify --output fitted` |
| SIDTD released Spanish-card frames, 51 test recordings | `Document_detector_training.zip` | `python reproduce.py sidtd --output fitted` |
| CrossVerify full layouts A and B, 1,920 test images per layout | `CrossVerify_layout_training.zip` | `python fit.py --output results` |
| IDSpace Slovak card, 384 fits reused on the original and expanded populations | `IDSpace_SVK_raw_training_reproduction.zip` | `python reproduce.py --measurements measurements --work run_cpu` |
| SIDTD native and standardized video resolution, the same 51 test recordings | `SIDTD_video_training.zip` | `python fit.py --output results/cached` |

### Start from the original images

Install the vision dependencies and CUDA versions listed in the selected archive's README. For example, to rebuild the registry-card subset from the original publisher images, run the following command inside `Document_detector_training.zip`. The command retrieves the selected images and frozen encoder weights, extracts the features and fits all three draws. Substitute `sidtd` to train on the released SIDTD frames.

```sh
python reproduce.py crossverify --from raw --allow-model-download --output fitted
```

For the full CrossVerify layouts, run `python fit.py --from images --allow-model-download --output results_images`. For the paired SIDTD video experiment, run `python register.py --output data/frames` followed by `python fit.py --from frames --frames data/frames --allow-model-download --output results/raw`. Each native-resolution frame and its standardized counterpart come from the same recording and time point.

For IDSpace, download the two pinned SVK archives and encoder weights listed in its README. The following command registers the images, measures the global and field features, fits the 384 models and evaluates the original 16,210 and expanded 28,326 test images. The expanded population contains the entire original population.

```sh
python reproduce.py --archives archives --sd-snapshot sd15_snapshot --mobile-weights mobilenet_v3_small-047dcff4.pth --work run
```
