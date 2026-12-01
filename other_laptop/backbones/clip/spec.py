"""CLIP ViT-B/16 (OpenAI) - image-text pretraining.

Trained on 400M image-text pairs, so its visual vocabulary is far broader than
ImageNet's object categories and includes documents, diagrams and manuscripts
as described in natural language.  A different inductive bias from DINOv2's
self-distillation, which is why it is worth running both rather than assuming
"modern backbone" means one thing.

Uses its own normalisation statistics (not ImageNet's) - pipeline.build_model
reads them from timm's data config.
"""
KIND = "timm"
TIMM_ID = "vit_base_patch16_clip_224.openai"
POOL = "cls+mean"
IMG = 224
NOTE = "400M image-text pairs; broad semantic vocabulary"
