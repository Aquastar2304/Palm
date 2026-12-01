"""ConvNeXt-V2 Base - the apples-to-apples CNN upgrade.

The honest control for "is the gain from modern pretraining, or just from
being a transformer?"  ConvNeXt-V2 is a convolutional network like AlexNet,
trained on ImageNet-22k, eleven years newer.  If it matches DINOv2 then
architecture is not the story; if it lands near AlexNet then the story is the
pretraining objective rather than the decade.

POOL = "pooled" because for a conv backbone timm's pooled output is global
average pooling, which is the natural analogue of AlexNet's fc7.
"""
KIND = "timm"
TIMM_ID = "convnextv2_base.fcmae_ft_in22k_in1k"
POOL = "pooled"
IMG = 224
NOTE = "modern CNN, ImageNet-22k; isolates architecture from pretraining"
