"""DINOv2 ViT-B/14 on hard-binarised tiles - ink or not ink, nothing else.

WHY

The strongest possible statement of "describe the writing, not the leaf".
Background divided out exactly as in dinov2_nobg, then thresholded with
Otsu, so every tile becomes two values.  Nothing of the leaf's colour,
fibre, staining, exposure or session survives - which is the appeal.

WHY IT MIGHT LOSE

Two reasons, worth stating before the number arrives so the result is not
rationalised afterwards:

  - Stroke weight is destroyed.  How thick and how confidently a hand
    presses is plausibly part of what separates a terse astrological
    table from running literary verse, and thresholding discards it.
  - A two-valued image is far outside the distribution DINOv2 was trained
    on.  Its features were learned from 142M natural photographs; a
    bi-level bitmap is nothing like one, and a frozen backbone cannot
    adapt to that.

So the honest expectation is that dinov2_nobg beats this.  Running both
turns "should we binarise?" - which the historical-manuscript literature
answers both ways - into a measurement on this dataset.

Measured on one tile: exactly 2 distinct values, about 14% ink.

Same checkpoint, pooling, resolution, tiles and manifest order as
backbones/dinov2, so the difference is the preprocessing alone.
"""
KIND = "timm"
TIMM_ID = "vit_base_patch14_dinov2.lvd142m"
CREATE_KWARGS = {"img_size": 224}
POOL = "cls+mean"
IMG = 224
PREPROC = "binarize"
NOTE = "DINOv2 ViT-B/14, background removed then Otsu-binarised"
