"""SigLIP ViT-B/16 - CLIP's successor with a sigmoid loss.

Generally outperforms CLIP of the same size on frozen-feature benchmarks.
Included as the stronger member of the image-text family; if CLIP shows any
signal, this should show more of it.
"""
KIND = "timm"
TIMM_ID = "vit_base_patch16_siglip_224.webli"
POOL = "cls+mean"
IMG = 224
NOTE = "sigmoid-loss image-text model; usually beats CLIP at equal size"
