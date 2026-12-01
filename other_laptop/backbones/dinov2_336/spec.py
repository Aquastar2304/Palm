"""DINOv2 ViT-B/14 at 336px - the same backbone, given the pixels it was
being denied.

WHY

Tiles are cut from the leaf strips at their NATIVE size, which the manifest
shows to be 288-353px square, and are then downsampled to 224 before the
model ever sees them.  So roughly 1.4x linear resolution - about half the
pixels - is thrown away at the last step, on a task whose signal is the
shape of individual Tamil characters.

336 is chosen rather than timm's default 518 for two reasons.  It is a
multiple of 14 (336/14 = 24, so 24x24 = 576 patch tokens against 224's
256), and it sits just below the native tile size, so every pixel the
model reads is a real photographed pixel rather than an interpolated one.
518 would upsample a 340px tile by 1.5x and pay 5x the compute to look at
pixels that were invented.

COST

Measured on a GTX 1650: 7.1 tiles/s at 224, 3.1 tiles/s at 336, so 2.3x.
58071 tiles is about 5.2 hours.

EVERYTHING ELSE IS HELD FIXED.  Same checkpoint, same cls+mean pooling,
same normalisation, same tiles, same manifest order - so Xtiles.npy here
is row-for-row comparable with backbones/dinov2/Xtiles.npy and the two can
be concatenated for a multi-scale representation without any realignment.
"""
KIND = "timm"
TIMM_ID = "vit_base_patch14_dinov2.lvd142m"
CREATE_KWARGS = {"img_size": 336}
POOL = "cls+mean"
IMG = 336
NOTE = "DINOv2 ViT-B/14 at 336px (576 patches) - resolution ablation vs 224"
