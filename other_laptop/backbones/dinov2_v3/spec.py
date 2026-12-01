"""DINOv2 ViT-B/14 - the primary candidate.

Self-supervised on LVD-142M with no labels at all, and explicitly designed so
that FROZEN features are linearly separable on unseen downstream tasks, which
is exactly how Project Palm uses a backbone.  AlexNet's fc7 is shaped by the
funnel of 1000 ImageNet object categories; a Tamil palm leaf is none of them,
so what survives that funnel is largely accidental.  DINOv2 has no such funnel.

POOL = "cls+mean" concatenates the CLS token with the mean of the patch
tokens, giving 2x the width.  The patch mean carries spatial/layout evidence
that a single CLS vector compresses away - and layout (horoscope grids for
astrology, yantras for Tantra) is the most plausible discriminative signal
in this dataset.

img_size=224 is forced via CREATE_KWARGS because timm defaults DINOv2 to 518,
which would be 5x the compute for no fair comparison. 224/14 = 16 patches.
"""
KIND = "timm"
TIMM_ID = "vit_base_patch14_dinov2.lvd142m"
CREATE_KWARGS = {"img_size": 224}
POOL = "cls+mean"
IMG = 224
NOTE = "self-supervised, 142M images; best frozen linear-probe features"
