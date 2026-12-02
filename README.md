# Project Palm

Domain classification of Tamil palm-leaf manuscripts from British Library
[Endangered Archives Programme](https://eap.bl.uk/) photographs — **without OCR
or transcription**.

Three classes: **Tantra**, **astrology**, **literature**.
345 manuscripts, 4,288 page crops, 73,121 tiles.

```
nested macro-F1   0.769 ± 0.006        (chance 0.333)
```

---

## Result

Frozen DINOv2 ViT-B/14 features, manuscript-grouped nested cross-validation,
a manuscript predicted by the mean class probability over its page crops.

| representation | dim | classifier | macro-F1 |
|---|---|---|---|
| **DINOv2** | 1536 | SVC (PCA → L2 → RBF) | **0.7692 ± 0.0058** |
| DINOv2 | 1536 | LightGBM | 0.7617 *(1 seed)* |
| DINOv2 + DCT | 1734 | SVC | 0.7175 ± 0.0140 |
| DCT | 198 | LightGBM | 0.6539 ± 0.0052 |
| DCT | 198 | SVC | 0.6429 ± 0.0121 |

Per class (seed 0): literature 0.819, astrology 0.750, Tantra 0.742.

Three findings worth stating plainly:

- **The representation does the work, not the classifier.** Swapping SVC for
  LightGBM moves the score by −0.008 on DINOv2 and +0.011 on DCT. Swapping the
  features moves it by 0.115.
- **Concatenating DINOv2 and DCT makes things worse** (−0.052, every seed). An
  RBF kernel measures distance over all dimensions, so features the kernel
  cannot exploit do not sit quietly — they dilute the ones that work.
- **An earlier headline of 0.741 was fold luck.** Twenty seeds on the smaller
  120-manuscript set gave 0.690 ± 0.022. Growing the set to 345 manuscripts
  both raised the score and cut the error bar by 3.8×.

## Interpretability

`shap_v3.py` runs two analyses, because neither answers the question alone.

**The reported model** (DINOv2 → PCA → SVC) concentrates 65% of its SHAP
attribution in 10 of 256 components. Those components are anonymous, so each is
paired with exemplar tiles — the crops scoring highest and lowest on it. That is
how the following was found:

> `corr(PC2, ink) = −0.497`, `corr(PC3, ink) = +0.401`

The model's two most influential components partly encode **how much writing is
on the page**, and blank-page rates differ by class (astrology 15.7%, Tantra
9.1%, literature 5.2%). An ablation sizes the effect: dropping the blankest 10%
of crops costs **0.007**, less than the run's own standard deviation. The
confound is real but minor.

**The DCT model** has 198 named features with physical meanings, so TreeSHAP on
it can say what the signal physically is:

| feature | meaning | Tantra | astrology | literature |
|---|---|---|---|---|
| `colper_8_16` | 4–8 vertical divisions across the leaf | 0.231 | **0.331** | 0.037 |
| `colper_2_4` | 1–2 vertical divisions | 0.098 | 0.032 | **0.361** |
| `rowper_32_64` | 16–32 text lines down the leaf | 0.214 | 0.109 | **0.232** |
| `diag_0_8` | diagonal energy | **0.177** | 0.058 | 0.118 |

We first read the column features as ruled grids and yantra frames. Inspecting
the pages that score highest on them did not support that: they are short,
damaged fragments. A tile is as tall as the leaf, so shorter leaves put more
vertical end-edges into tiles, and the column features track **leaf shape**
(Spearman ρ = −0.82 for `colper_4_8`).

Leaf format is itself a domain cue here — median length ÷ height is 11.1 for
literature against 7.8 for astrology and 7.0 for Tantra — and **aspect ratio alone
reaches macro-F1 0.531 ± 0.004**, well below the main model's 0.769. Line pitch
(`rowper_32_64`) is the strongest cue independent of shape (ρ = 0.02). Diagonal
energy responds to drawn figures on some Tantra pages, but also to near-blank
leaves, so it is not a clean diagram detector.

## Pipeline

```
IIIF manifest
   → page fetch (leaf located on a cheap preview, only its regions pulled)
   → leaf crop
   → square tiles, side = leaf height, 50% overlap, std ≥ 6
   → frozen backbone, 224×224, cls ⊕ patch-mean           → 1536-d per tile
   → L2 → mean → L2                                       → one vector per crop
   → PCA → L2 → SVC(rbf)
   → mean probability over a manuscript's crops           → prediction
```

Tiles are square with side `min(w, h)`, which for a palm leaf *is* the leaf's
height. Resizing a tile to a fixed grid therefore expresses DCT frequencies in
**cycles per leaf height** rather than cycles per pixel — scan-resolution
independent, and free from how the tiler already works.

## Layout

| path | what |
|---|---|
| `scripts/palm_v2.py` | leaf detection, tiling, informativeness filter |
| `New Dataset/v3_select.py` | manuscript selection, archive-confound balancing |
| `New Dataset/v3_collect.py` | IIIF fetching and cropping |
| `other_laptop/pipeline.py` | feature extraction, pooling, data loading |
| `other_laptop/dct.py` | DCT spectral features (198 named dims) |
| `other_laptop/merge_v3.py` | merges the two collection rounds |
| `other_laptop/run_v3.py` | nested-CV evaluation |
| `other_laptop/shap_v3.py` | SHAP for both models |
| `other_laptop/layout.py` | 26 hand-written structural features |
| `other_laptop/backbones/*/spec.py` | one file per representation tried |
| `other_laptop/results/` | logs, nested-CV results, SHAP report and charts |

## Reproducing

```bash
python "New Dataset/v3_select.py"      # choose manuscripts
python "New Dataset/v3_collect.py"     # fetch and crop (slow; be polite to the server)
python other_laptop/merge_v3.py        # build data_merged/
python other_laptop/dct.py             # DCT features
python other_laptop/run_v3.py --seeds 5
python other_laptop/shap_v3.py
```

`run_v3.py` takes `--backbone`, `--fuse`, `--clf {svc,lgbm}`, `--drop-blank`.
`PALM_DATA` points the pipeline at an alternative dataset export.

## Not included

- **Manuscript images.** Every `.jpg` in this project is a British Library EAP
  page or a crop of one. The licence for redistributing them has not been
  established, so the repository ships the code that fetches them, not the
  images themselves.
- **Cached features** (`*.npy`) — hundreds of MB each, and rebuildable.
- **Papers** in `reference/` — published work, not ours to mirror.

## Known gaps

- The backbone comparison (SigLIP, CLIP, ConvNeXt-V2, AlexNet, fusion) was run
  on an older 159-manuscript 4-class dataset and has **not** been repeated on
  the merged set. SigLIP led there by 0.008, which is inside the noise.
- Four DINOv2 variants (336 px, ViT-L, background-removed, Otsu-binarised) have
  specs but were never built. Untested, not rejected.
- The only fine-tuning attempt is a 1-epoch smoke test scoring 0.100 — chance.
  That is not evidence that fine-tuning fails.
- 36 of 79 errors are a single symmetric pair, Tantra ↔ astrology. A label audit
  of those cases has not been completed.
