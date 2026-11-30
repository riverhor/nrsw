# Dataset sources

| Dataset | Material | Source |
| --- | --- | --- |
| CrossVerify | Generated identity documents and registry cards | [Versioned publisher record and checksums](https://doi.org/10.5281/zenodo.23136723) |
| IDSpace | Generated Slovak identity cards and simulated scans | [Pinned dataset](https://huggingface.co/datasets/cactuslab/IDSpace/tree/a3de23b950d55a39fbd36cfaee16bd260c4d457d) · [Research paper](https://arxiv.org/abs/2609.03052) |
| SIDTD | Physical captures of mock identity documents | [Dataset paper and access information](https://doi.org/10.1038/s41597-024-04160-9) |

Use the publisher's license and cite the source when redistributing images. The model can also be fitted to other registered layouts using your own reference images and annotations.

## Reproduce a detector or check a paper result

The [IDSpace example](../examples/idspace/README.md) provides a fixed demonstration split and a command to train and evaluate the current detector. To build a detector on your own split, follow the [training guide](training.md). To check the paper's comparisons, use the [aggregate data and verifier](results.md).

### Archived training packages

The table identifies the fitting experiments underlying the archived releases. These self-contained releases use their own environment and original maximum rule. Their standalone scores and associated cutoffs therefore correspond to the maximum control. The paper's equal-weight estimates were recomputed from the matching fitted branch scores on the same splits. Use the [research results](results.md) for the equal-weight endpoints and intervals.

| Evaluation | Archived package |
| --- | --- |
| CrossVerify registry-card subset and SIDTD released frames | `Document_detector_training.zip` |
| CrossVerify full layouts A and B | `CrossVerify_layout_training.zip` |
| IDSpace original and expanded test populations | `IDSpace_SVK_raw_training_reproduction.zip` |
| SIDTD native and standardized video frames | `SIDTD_video_training.zip` |

The input images are available from the publishers listed above. The larger study additionally uses the specified splits, encoder checkpoints, fitted branches and paired resampling weights. See each research package for the requirements and fitting roles.
