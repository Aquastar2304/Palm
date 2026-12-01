# Project Palm - backbone comparison

Self-contained. Copy this whole folder to the GPU machine, run three commands,
copy `results/` back.

## What this answers

Every Project Palm result so far sits in a narrow band around **0.55 source
macro-F1**, across 26 classifiers and 95 runs. Three different changes to the
*representation* (PCA on/off, post-ReLU, PCA-whitening) all landed inside the
measurement noise. That points at the frozen **AlexNet fc7** features as the
binding constraint rather than the classifier.

This folder tests that directly: same crops, same tiles, same folds, same
voting, same classifiers - **only the backbone changes**.

## Install

```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

Install torch separately with that index URL. A plain `pip install torch`
gives a CPU-only build that silently ignores the GPU.

## Run

```
python check_setup.py                          # 10 s - fails fast if anything is wrong
python run_all.py --only alexnet --limit 2000  # ~1 min smoke test
python run_all.py --only alexnet               # the CONTROL
python run_all.py                              # everything else
```

### Why run AlexNet first

AlexNet is the **control, not a candidate**. Its answer is already known from
the original machine: **LDA at group5/pca256 gives 0.5407**. If this machine
reproduces roughly that number, the crops, tiles, labels, folds and voting all
survived the transfer and every other backbone's delta can be trusted.

If it does *not* reproduce, stop. Something broke in the copy, and no other
result is meaningful until it is fixed.

## The backbones

| folder | model | why it is here |
|---|---|---|
| `alexnet` | AlexNet fc7 (pre-ReLU) | the control - the known ~0.55 ceiling |
| `dinov2` | DINOv2 ViT-B/14 | **primary candidate** - frozen features are its design goal |
| `clip` | CLIP ViT-B/16 | image-text pretraining, different inductive bias |
| `siglip` | SigLIP ViT-B/16 | CLIP's stronger successor |
| `convnextv2` | ConvNeXt-V2 Base | a *CNN* like AlexNet, 11 years newer - separates
architecture from pretraining |

Each folder holds one backbone's spec, features and results. To add another,
copy a `spec.py`, change `TIMM_ID`, and `run_all.py` picks it up automatically.

## How to read the result

**The standard error at n=159 manuscripts is +/-0.039.** A delta smaller than
about 0.04 is a tie, not an improvement, whichever way it points. `run_all.py`
says this explicitly at the end of every run, and will tell you whether the
best delta cleared the bar.

Three outcomes, all of them informative:

- **A backbone clears +0.04** - the ceiling was AlexNet. Run LOSO on that one
  to confirm (the command is printed for you).
- **Everything lands inside the noise** - this is a real finding, not a failed
  experiment. Two architectures eleven years apart, one supervised on object
  categories and one self-supervised on 142M images, agreeing on the same
  ceiling says the limit is the *task*: domain may not be reliably readable
  from leaf photographs without reading the script. That is a far stronger
  claim than "AlexNet was not good enough", and it redirects the work toward
  explicit layout features (table rules for astrology, yantra symmetry for
  Tantra) or toward OCR.
- **It crashes** - `check_setup.py` output plus the traceback says why.

## Bringing results back

You only need:

```
results/summary.csv          every run, with deltas against AlexNet
results/run_log.txt
backbones/*/results.csv
backbones/*/confusion.txt
backbones/*/meta.json
```

Leave the `.npy` files - they are large and regenerable.

## Useful flags

```
python run_all.py --list                     what is available, what is done
python run_all.py --only dinov2,clip         a subset
python run_all.py --skip-extract             reuse features, retrain only
python run_all.py --batch 16                 if VRAM is tight
python run_all.py --loso --skip-extract --only dinov2 --models LDA
```

Extraction is the slow part and is cached in `Xtiles.npy`, so `--skip-extract`
makes retraining nearly instant.

## Timings

Per backbone, 58,071 tiles.

**Measured on the origin machine (GTX 1650, 4 GB):**

| backbone | rate | extraction |
|---|---|---|
| AlexNet | 238 tiles/s | **4.2 min** |
| DINOv2 ViT-B/14 | 7 tiles/s | **~140 min** |

That 34x gap is not a mistake. The GTX 1650 (TU117) is the one Turing chip
Nvidia shipped **without tensor cores**, so fp16 gives it no speedup at all on
the large matmuls a ViT is made of. Convolutional backbones still run fast
because cuDNN's conv kernels are well optimised; transformers do not.

**Extrapolated for cards that do have tensor cores** (not measured - treat as
a rough guide):

| GPU | AlexNet | ViT-B |
|---|---|---|
| GTX 1650 (no tensor cores) | 4 min | **140 min** |
| RTX 3060 / 4060 | ~4 min | ~12-20 min |
| RTX 4070 / 4080 / 4090 | ~4 min | ~4-8 min |

Two things follow from this:

1. **AlexNet stays near 4 minutes on any card.** Its bottleneck is JPEG decode
   on the CPU, not the GPU. More `--workers` helps it; a better GPU does not.
2. **On a fast card the loader becomes the ceiling again** at roughly 240
   tiles/s, i.e. about 4 minutes. If a ViT finishes near that figure, raise
   `--workers` rather than assuming the GPU is saturated.

Training adds roughly 10-20 minutes per backbone at group5 for all five
classifiers. LOSO is 159 folds - hours - so only run it on something that has
already cleared the noise floor.

## If something looks wrong

**`note: N tile(s) recomputed in fp32 after a non-finite mixed-precision
result`** - normal, not an error. AlexNet has no normalisation layers and its
`fc6` outputs exceed what fp16 can represent for about 6% of tiles, which
yields inf and then NaN. The pipeline detects this per batch and silently
redoes those tiles in full fp32. You should see roughly 3,456 for AlexNet and
zero for every other backbone.

**`RuntimeError: N of 58071 tile rows are NaN or inf`** - the guard above
failed to recover. Re-run that backbone with `--no-fp16`. Nothing poisoned is
ever written to disk or passed to training.

**Extraction crawls at a few tiles per second** - either you are on a card
without tensor cores (see above) or torch fell back to CPU. `check_setup.py`
distinguishes the two.

**`CUDA out of memory`** - lower `--batch`. ViT-B/14 peaks around 0.7 GB at
batch 32, so this should only appear on a card already busy with something
else.
