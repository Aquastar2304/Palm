"""DINOv2 ViT-L/14 - the same self-supervised family, three times larger.

WHY

With 120 labelled manuscripts, fine-tuning 11M parameters scored 0.445
against 0.741 for a frozen backbone with a tuned classifier.  The lesson
is that capacity must go somewhere the labels cannot overfit it, and the
only such place is the FROZEN representation.  So the move is a bigger
backbone used for inference only, never a bigger trainable head.

ViT-L/14 gives 1024-wide tokens against ViT-B's 768, so cls+mean yields
2048 dimensions rather than 1536.  Everything else is held identical -
same LVD-142M checkpoint family, same pooling, same 224px input, same
tiles, same manifest order - so this isolates model size alone, and its
Xtiles.npy stays row-for-row comparable with backbones/dinov2.

COST

ViT-L is roughly 3x ViT-B in FLOPs.  ViT-B at 224 measured 7.1 tiles/s on
a GTX 1650, so expect around 2.4 tiles/s and about 6.7 hours for 58071
tiles.  The checkpoint is about 1.2 GB and downloads on first use.

224 is kept rather than 336 deliberately: changing size and resolution at
once would confound the two, and backbones/dinov2_336 is the experiment
that isolates resolution.
"""
KIND = "timm"
TIMM_ID = "vit_large_patch14_dinov2.lvd142m"
CREATE_KWARGS = {"img_size": 224}
POOL = "cls+mean"
IMG = 224
NOTE = "DINOv2 ViT-L/14 at 224px, 2048-d - model-size ablation vs ViT-B"
