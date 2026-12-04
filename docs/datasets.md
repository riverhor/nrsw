# Study collections

| Collection | Material used in the study | Role |
| --- | --- | --- |
| [CrossVerify](https://doi.org/10.5281/zenodo.23136723) | Synthetic fictional ID (A) and registry card (B) with local copy–move edits | B subset, 284 images in 71 records. Full A and full B, 1,920 images in 480 records per layout. The B subset overlaps full B. |
| [IDSpace](https://huggingface.co/datasets/cactuslab/IDSpace/tree/a3de23b950d55a39fbd36cfaee16bd260c4d457d) | Slovak ID templates and simulated scans with field replacement and text redrawing | 16,210 primary test images in 1,411 source groups, including 5,508 genuine views and 10,702 edited views. |
| [IDNet Arizona](https://zenodo.org/records/13852757) and [California](https://zenodo.org/records/13854897) | Synthetic driving licences with same-text redraws | Paired comparisons of standalone field scores after exclusion of SVK portrait-key matches. |
| [Completion certificates](https://data.mendeley.com/datasets/stj9bdvzkm/1) | Ten certificate templates and five digital edit procedures | Estimate peak discrimination when an edit procedure is omitted from training. |
| [FantasyID](https://zenodo.org/records/17063366) | Paired captures of printed mock IDs with multi-field digital edits | Compare each original capture with its edited counterpart across three layouts. |
| [MIDV-DM](https://zenodo.org/records/18861850) | Photographs of Albanian and Estonian mock IDs with small character edits | Compare matched captures, the affected fields and the maximum across fields. |

The main paired evaluations fit the standalone peak with 50 genuine references and 15 tagged forgeries. Detector training budgets and permitted local supervision vary by receiver. A fixed receiver retains its training information, scores and test documents when evidence is added. CrossVerify B subset uses 3 fits, full A and B use 36 each, and SVK uses 24. See manuscript Tables 4–6 for source roles, splits and receiver inputs.

The [IDSpace gallery example](../examples/idspace/README.md) has its own fixed split and operating thresholds. Obtain raw study images from the publishers and observe their terms. The score-replay archives use anonymous fit and source indices.
