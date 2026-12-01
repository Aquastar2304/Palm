"""Hand-written layout features - see layout.py for what they measure.

KIND = "precomputed": there is nothing to run over the tiles.  layout.py
builds Xcrop.npy directly from the full crop images, because the structure
these features describe - ruled lines, line spacing, column gaps - lives at
the scale of the whole leaf, not inside a 224x224 tile.

26 dimensions, so "pca256" is skipped and only "full" is meaningful.
"""
KIND = "precomputed"
POOL = "n/a"
IMG = 0
NOTE = "26 hand-written structure features - ruled lines, spacing, strokes"
