"""DCT spectral features - see dct.py for what they measure and why.

KIND = "precomputed": there is no network to run over the tiles.  dct.py
writes Xcrop.npy directly, having already pooled per-tile spectra into a
per-crop mean and sd, so pipeline.extract / pipeline.pool are skipped.

198 dimensions, every one of them named in feature_names.json - which is the
point of this backbone.  DINOv2 scores higher but its 1536 dimensions have no
human meaning, so SHAP over them explains nothing a reader can act on.  These
features are things you can point at on a photograph of a leaf.
"""
KIND = "precomputed"
POOL = "n/a"
IMG = 0
NOTE = "198 named DCT spectral features - line pitch, ruling, diagonal energy"
