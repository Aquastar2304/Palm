"""DINOv2 ViT-B/14 with the leaf divided out, writing kept in grey.

WHY

A palm leaf is not a clean page.  It is fibrous, stained, unevenly lit,
and a different colour in every photo session.  A frozen backbone
describing a 224px tile spends much of its capacity on that surface - and
the surface is precisely the part that does not generalise, since it is a
property of the leaf and the lamp rather than of the text.

LeafPreproc("nobg") estimates the background with a wide Gaussian blur and
DIVIDES it out, because uneven illumination is multiplicative: a shadowed
corner scales the values there, it does not offset them.  The result is
rescaled on 1st/99th percentiles so a single specular highlight cannot set
the range, then written to three identical channels so the pretrained
conv stem still applies unchanged.

Grey is kept rather than thresholded.  Stroke weight, contrast and the
faint strokes near the threshold all survive, and the statistics stay
closer to the natural images DINOv2 was trained on.  Its hard-threshold
counterpart is backbones/dinov2_binary; running both is the experiment.

Measured on one tile: 255 distinct grey levels retained, mean 147, std 48.

Everything else is held fixed - same checkpoint, same cls+mean pooling,
224px, same tiles, same manifest order - so Xtiles.npy stays row-for-row
comparable with backbones/dinov2 and the difference is preprocessing alone.
"""
KIND = "timm"
TIMM_ID = "vit_base_patch14_dinov2.lvd142m"
CREATE_KWARGS = {"img_size": 224}
POOL = "cls+mean"
IMG = 224
PREPROC = "nobg"
NOTE = "DINOv2 ViT-B/14, background divided out, grey retained"
