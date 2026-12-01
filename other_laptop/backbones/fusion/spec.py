"""Feature fusion - every backbone's crop vectors concatenated.

Not a backbone at all.  KIND = "precomputed" tells run_all.py there is nothing
to run over the tiles: run_overnight.py builds Xcrop.npy here by taking each
real backbone's crop features, L2-normalising each block SEPARATELY so none
dominates by magnitude, concatenating them, and L2-normalising the result.

The hope is complementary errors.  DINOv2 is self-supervised on photographs,
ConvNeXt-V2 is supervised on ImageNet-22k object labels, CLIP and SigLIP are
image-text models, AlexNet is 2012 fc7.  Five pretraining objectives make five
different mistakes, and a classifier shown all five can sometimes recover what
each alone misses.  It can also just add noise - that is what the run decides.

PCA-256 is still fitted inside each training fold, so the concatenated width
is not what the classifier actually sees.
"""
KIND = "precomputed"
POOL = "n/a"
IMG = 224
NOTE = "all backbones concatenated - complementary errors"
