# Gallery Prototype Refinement (GPR)

Training-free post-processing for cloth-changing person re-identification.

> **Status:** the manuscript is under review. The code and the checkpoints are
> released so that the reported numbers can be checked during review.

Gallery Prototype Refinement (GPR) is a training-free post-processing step for
cloth-changing person re-identification. It requires no training, no auxiliary
modality, and no change to the encoder: it takes the gallery features a frozen model
already produces, clusters them, and matches each query against cluster centroids
rather than against individual images. The partition itself uses no labels; the single
weight is calibrated once on a small probe set and then fixed.

The starting point is a measurement rather than an assumption. Re-ranking, the standard
gallery-side correction in general re-identification, assumes that a query's nearest
neighbours share its identity. After a change of clothing that assumption inverts: the
true match leaves the neighbourhood while a similarly dressed stranger enters it. On
PRCC, six re-ranking configurations change mean average precision by exactly zero on
each encoder we test; on LTCC they degrade it. Query expansion, which needs only one-way
similarity, still gains 6.3 mAP on the same features, so the failure is specific to
reciprocity rather than to neighbourhood methods in general.

GPR replaces the pairwise relation with a set-level one. Because clothing varies inside
a cluster while identity does not, the centroid retains the identity component and
suppresses the garment component. On PRCC it raises the strongest published
cloth-changing model from 62.42 to 70.73 mAP, and it improves all five encoders we
evaluate, including a released checkpoint we did not train. The gain survives an
inductive split in which clusters are built on one half of the gallery and queries are
scored on the other, and a comparable gain appears on Market-1501, where no clothing
change occurs.

The paper also reports where the refinement does not help --- singleton clusters,
correlated frames, impure clusters, rankings that are already consistent, and a domain
gap --- and
closes with an evaluation point: transductive post-processing changes the retrieval
granularity, so two mAP numbers are comparable only if that granularity agrees.

This repository contains the implementation, the evaluation protocol, and the scripts
that produce every number and figure in the paper. It does not contain the datasets.
The encoders we trained are distributed through the Baidu Netdisk share below;
third-party checkpoints must be obtained from their original sources under their own
licences, which are not covered by the licence of this code. A SHA-256 checksum file
records the exact artifacts used, so that a reproduction can confirm it is running
against the same data.

---

## Layout

```
src/iareid/        core implementation (metrics, clustering, prototype scoring)
experiments/       one script per experiment in the paper
scripts/           table and figure generation
tools/             small utilities
tests/             unit tests
configs/           experiment configurations
results/           recorded result files (JSON)
CHECKSUMS.sha256   digests of checkpoints and feature dumps
```

## Installation

```
pip install -r requirements.txt
pip install -e .
```

Python 3.10 or newer. The code runs on CPU; a GPU is only needed to extract
features from an encoder.

## Reproducing a result

Every table entry is produced by a script under `experiments/`. For example, the
zero-shot LTCC setting:

```
python experiments/quick_eval.py \
    --emb results/emb_ltcc_fixed/csci_cc.npz \
    --label ltcc_csci --camera-filter true
```

Each script writes a JSON record to `results/journal/`, so a reported number can be
traced to the run that produced it. `experiments/transfer_ci.py` additionally reports
the paired-bootstrap interval over queries.

## Data and checkpoints

**The encoders we trained are on Baidu Netdisk**, with the SHA-256 digests that
`CHECKSUMS.sha256` verifies:

> **Baidu Netdisk:** <https://pan.baidu.com/s/1sYVMeIgNYjfyF8bOPchi5Q?pwd=13uy>
> — extraction code: `13uy`

| File | Size | Encoder / benchmark |
|---|---|---|
| `ckpt/resnet50_prcc.pth` | 91 MB | ResNet-50 trained on PRCC |
| `ckpt/resnet50_ltcc.pth` | 91 MB | ResNet-50 trained on LTCC |
| `ckpt/dinov3b_prcc.pth` | 327 MB | DINOv3-B trained on PRCC |
| `ckpt/dinov3b_ltcc.pth` | 327 MB | DINOv3-B trained on LTCC |
| `ckpt/market1501.pth` | 96 MB | ResNet-50 trained on Market-1501 |

These are the frozen encoders the paper evaluates. GPR itself has no weights: it is
a post-processing step, so any encoder can be substituted.

**No dataset and no third-party checkpoint is redistributed here**, because their
licences do not clearly permit it.

| Asset | Obtain from |
|---|---|
| PRCC | the authors' release, after accepting their terms |
| LTCC | the authors' release |
| CCVID | the authors' release (built from FVG; CC BY-NC-SA 4.0) |
| DeepChange | the authors' release, which requires a signed data-access agreement |
| CCV-S | the authors' release |
| Market-1501 | the authors' release |
| CSCI checkpoint | the CSCI authors; check whether their licence permits redistribution |
| DIFFER checkpoint | the DIFFER authors; same check |

Once the files are in place, verify them against `CHECKSUMS.sha256`:

```
sha256sum -c CHECKSUMS.sha256
```

## Licence

The source code is released under the MIT licence; see `LICENSE`. That licence covers
the code in this repository only. It does not extend to the datasets or to any
third-party checkpoint, each of which remains under its original terms.

## Citation

```
@unpublished{gpr2026,
  title  = {Gallery Prototype Refinement: Training-Free Test-Time Calibration for
            Cloth-Changing Person Re-Identification},
  author = {<authors>},
  note   = {Manuscript under review, IEEE Transactions on Image Processing},
  year   = {2026}
}
```
