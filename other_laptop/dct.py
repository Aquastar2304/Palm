# -*- coding: utf-8 -*-
"""DCT features - the page read as a spatial-frequency spectrum.

    python dct.py                 builds backbones/dct_v3/Xcrop.npy

WHY THIS EXISTS

DINOv2 reads a tile as TEXTURE: what ink and leaf surface look like close up.
The DCT reads the same tile as a SPECTRUM - how much of the page's variation
sits at each spatial frequency and orientation.  That is the natural language
for what the three classes are supposed to differ in:

    astrology    ruled horoscope grids  -> energy on BOTH axes, low frequency
    Tantra       yantra geometry        -> diagonal / off-axis energy
    literature   dense running text     -> one sharp row-periodicity peak
                                           (the line pitch) and little else

THE SCALE TRAP, AND WHY THIS SETUP AVOIDS IT

A DCT on raw pixels measures cycles per PIXEL.  The same manuscript shot at a
different resolution would land on different frequencies, and the feature
would end up describing the camera rather than the script.

palm_v2.tile_boxes cuts every tile as a square of side min(w, h) - and for a
palm leaf that is the leaf's HEIGHT.  Resizing each tile to SIDE x SIDE
therefore expresses every frequency in CYCLES PER LEAF HEIGHT, which is a
property of the manuscript.  This is the entire reason the feature is
comparable across manuscripts, and it is a free consequence of how palm_v2
already tiles.

UNITS - HALVE THE INDEX TO GET A LINE COUNT

DCT-II basis function k completes k/2 cycles across the tile, so an index of
k means k/2 CYCLES PER LEAF HEIGHT.  A page with 12 text lines down the leaf
peaks at peak_row_u ~= 24, not 12 (verified on synthetic stripes).  So when
reading any rowper_*/colper_*/peak_* value as a count of lines or rules,
HALVE it.  Band rowper_16_32 is therefore 8-16 lines per leaf height, which
is about where real Tamil palm-leaf text sits.

Each tile is z-scored before the transform, so C[0,0] (the DC term, i.e. mean
brightness) is empty by construction and the spectrum describes structure
rather than how dark the leaf is.  An orthonormal DCT-II of a unit-variance
tile places total energy at SIDE*SIDE, so every band FRACTION below is on a
directly comparable scale.

Downsampling to SIDE is itself a low-pass, so the highest band is attenuated.
That attenuation is identical for every tile, and the features are fractions
of total energy, so it biases no class.

AXIS CONVENTION

a[y, x] -> C[u, v]:  u is VERTICAL frequency (variation DOWN the page), v is
HORIZONTAL frequency (variation ACROSS it).  Hence:

    rowper_*   (v ~ 0, u > 0)   periodicity down the page  = text line pitch
    colper_*   (u ~ 0, v > 0)   periodicity across it      = vertical ruling
    diag_*     (u > 0, v > 0)   genuinely 2-D structure    = grids, yantras

A crop's vector is the per-tile MEAN and SD of these, so the SD half records
how much the page changes from one window to the next - a blank margin beside
a dense block reads differently from uniform text.
"""
import os
import sys
import json
import time

import numpy as np
from PIL import Image
from scipy.fft import dctn

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("PALM_DATA", os.path.join(HERE, "data_merged"))
sys.path.insert(0, HERE)
import pipeline  # noqa: E402  (must follow the PALM_DATA default above)

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

BACKBONE = "dct_v3"
SIDE = 128          # tile is resampled to this; frequency = cycles/leaf-height
LOW = 8             # keep this low-frequency block of coefficients verbatim
AXIS_TOL = 2        # |v| <= AXIS_TOL still counts as "on the vertical axis"
RAD_EDGES = [0, 2, 4, 8, 16, 32, 64, 10 ** 9]
BAND_EDGES = [0, 2, 4, 8, 16, 32, 64, 10 ** 9]
DIAG_EDGES = [0, 8, 16, 32, 10 ** 9]

Image.MAX_IMAGE_PIXELS = None


def _lab(e):
    return "hi" if e > SIDE else str(int(e))


def _build_masks():
    """Flattened float masks, so each band is one BLAS dot product per tile."""
    u = np.arange(SIDE, dtype=np.float32)[:, None] + np.zeros((1, SIDE), np.float32)
    v = np.zeros((SIDE, 1), np.float32) + np.arange(SIDE, dtype=np.float32)[None, :]
    r = np.hypot(u, v)
    nodc = ~((u == 0) & (v == 0))

    masks, names = [], []
    for i in range(len(RAD_EDGES) - 1):
        masks.append(nodc & (r > RAD_EDGES[i]) & (r <= RAD_EDGES[i + 1]))
        names.append("rad_%s_%s" % (_lab(RAD_EDGES[i]), _lab(RAD_EDGES[i + 1])))
    for i in range(len(BAND_EDGES) - 1):
        masks.append(nodc & (v <= AXIS_TOL)
                     & (u > BAND_EDGES[i]) & (u <= BAND_EDGES[i + 1]))
        names.append("rowper_%s_%s" % (_lab(BAND_EDGES[i]),
                                       _lab(BAND_EDGES[i + 1])))
    for i in range(len(BAND_EDGES) - 1):
        masks.append(nodc & (u <= AXIS_TOL)
                     & (v > BAND_EDGES[i]) & (v <= BAND_EDGES[i + 1]))
        names.append("colper_%s_%s" % (_lab(BAND_EDGES[i]),
                                       _lab(BAND_EDGES[i + 1])))
    off = (u > AXIS_TOL) & (v > AXIS_TOL)
    for i in range(len(DIAG_EDGES) - 1):
        masks.append(off & (r > DIAG_EDGES[i]) & (r <= DIAG_EDGES[i + 1]))
        names.append("diag_%s_%s" % (_lab(DIAG_EDGES[i]),
                                     _lab(DIAG_EDGES[i + 1])))

    M = np.asarray(masks, dtype=np.float32).reshape(len(masks), -1)
    return u, v, r, nodc, M, names


_U, _V, _R, _NODC, _MASKS, BAND_NAMES = _build_masks()
_NODC_F = _NODC.astype(np.float32).ravel()
_UW = (_U * _NODC).ravel()
_VW = (_V * _NODC).ravel()
_ROW_F = (_NODC & (_V <= AXIS_TOL)).astype(np.float32).ravel()
_COL_F = (_NODC & (_U <= AXIS_TOL)).astype(np.float32).ravel()
_LOW_F = (_NODC & (_R <= 8)).astype(np.float32).ravel()
_MID_F = (_NODC & (_R > 8) & (_R <= 32)).astype(np.float32).ravel()
_HIGH_F = (_NODC & (_R > 32)).astype(np.float32).ravel()
_LOGN = float(np.log(_NODC.sum()))

SCALARS = ["centroid_u", "centroid_v", "aniso_row_col", "spec_entropy",
           "frac_low", "frac_mid", "frac_high",
           "peak_row_u", "peak_row_frac", "peak_col_v", "peak_col_frac"]

NAMES_TILE = ([
    "dct_u%dv%d" % (a, b)
    for a in range(LOW) for b in range(LOW) if not (a == 0 and b == 0)
] + BAND_NAMES + SCALARS)

NAMES = ([n + "_m" for n in NAMES_TILE] + [n + "_s" for n in NAMES_TILE])


def tile_features(img):
    """One resampled, z-scored tile -> one vector. None if the tile is flat."""
    a = np.asarray(img, dtype=np.float32)
    sd = float(a.std())
    if sd < 1e-6:
        return None
    a = (a - a.mean()) / sd

    C = dctn(a, type=2, norm="ortho")
    E = (C * C).astype(np.float32)
    Ef = E.ravel()
    tot = float(_NODC_F @ Ef) + 1e-12

    low = np.log1p(np.abs(C[:LOW, :LOW])).ravel()[1:]      # drop the DC term
    bands = (_MASKS @ Ef) / tot

    erow = float(_ROW_F @ Ef)
    ecol = float(_COL_F @ Ef)

    p = Ef * _NODC_F / tot
    nz = p > 0
    ent = float(-(p[nz] * np.log(p[nz])).sum() / _LOGN)

    # dominant periodicity down the page: the text line pitch, in cycles per
    # leaf height.  Taken off the near-axis strip rather than the whole plane,
    # so a strong diagonal cannot masquerade as a line rhythm.
    rowprof = E[:, :AXIS_TOL + 1].sum(axis=1)
    rowprof[0] = 0.0
    pu = int(rowprof.argmax())
    colprof = E[:AXIS_TOL + 1, :].sum(axis=0)
    colprof[0] = 0.0
    pv = int(colprof.argmax())

    scal = np.array([
        float(_UW @ Ef) / tot,
        float(_VW @ Ef) / tot,
        (erow - ecol) / (erow + ecol + 1e-12),
        ent,
        float(_LOW_F @ Ef) / tot,
        float(_MID_F @ Ef) / tot,
        float(_HIGH_F @ Ef) / tot,
        float(pu),
        float(rowprof[pu]) / tot,
        float(pv),
        float(colprof[pv]) / tot,
    ], dtype=np.float32)

    return np.concatenate([low.astype(np.float32), bands, scal])


def build():
    t0 = time.time()
    man = pipeline.load_manifest()
    byc = pipeline.crop_groups(man)
    y, g, yc, gc, classes = pipeline.load_labels()

    print("data     : %s" % pipeline.DATA)
    print("tiles    : %d  from %d crops" % (len(man), len(byc)))
    print("features : %d per tile  ->  %d per crop (mean and sd)"
          % (len(NAMES_TILE), len(NAMES)))

    X = np.zeros((len(byc), len(NAMES)), dtype=np.float32)
    failed, flat = [], 0

    for j, (rel, rows) in enumerate(byc.items()):
        path = os.path.join(pipeline.DATA, rel.replace("/", os.sep))
        vecs = []
        try:
            with Image.open(path) as im:
                grey = im.convert("L")
                for i in rows:
                    x0, y0, x1, y1 = man[i][1:]
                    tile = grey.crop((x0, y0, x1, y1)).resize(
                        (SIDE, SIDE), Image.BILINEAR)
                    f = tile_features(tile)
                    if f is None:
                        flat += 1
                    else:
                        vecs.append(f)
        except Exception as exc:                       # noqa: BLE001
            failed.append((rel, "%s: %s" % (type(exc).__name__, exc)))
            continue

        if not vecs:
            failed.append((rel, "no usable tile"))
            continue

        A = np.asarray(vecs, dtype=np.float32)
        X[j] = np.concatenate([A.mean(0), A.std(0)])

        if (j + 1) % 250 == 0 or j + 1 == len(byc):
            done = j + 1
            rate = done / max(time.time() - t0, 1e-9)
            print("    crop %4d/%d   %.1f crops/s   ETA %.1f min"
                  % (done, len(byc), rate,
                     (len(byc) - done) / max(rate, 1e-9) / 60))

    if failed:
        print("  %d crop(s) produced nothing:" % len(failed))
        for rel, why in failed[:10]:
            print("    %s  %s" % (rel, why))
    if flat:
        print("  %d flat tile(s) skipped (std < 1e-6)" % flat)

    assert len(X) == len(yc) == len(gc), "feature/label length mismatch"
    if not np.isfinite(X).all():
        raise RuntimeError("DCT features contain NaN or inf")

    mu = X.mean(0)
    sd = X.std(0)
    dead = [NAMES[i] for i in range(len(NAMES)) if sd[i] < 1e-6]
    Z = (X - mu) / np.maximum(sd, 1e-6)

    folder = os.path.join(pipeline.BACKBONE_DIR, BACKBONE)
    os.makedirs(folder, exist_ok=True)
    np.save(os.path.join(folder, "Xcrop.npy"), Z.astype(np.float32))
    np.save(os.path.join(folder, "Xcrop_raw.npy"), X)
    with open(os.path.join(folder, "feature_names.json"), "w",
              encoding="utf-8") as fh:
        json.dump(NAMES, fh, indent=1)
    with open(os.path.join(folder, "meta.json"), "w", encoding="utf-8") as fh:
        json.dump({"dim": int(Z.shape[1]), "crops": int(Z.shape[0]),
                   "tiles": len(man), "side": SIDE, "low_block": LOW,
                   "failed": len(failed), "flat_tiles": flat,
                   "dead_features": dead,
                   "data": pipeline.DATA,
                   "built": time.strftime("%Y-%m-%d %H:%M:%S")}, fh, indent=1)

    print()
    print("  dct -> %s  in %.1f min" % (Z.shape, (time.time() - t0) / 60))
    if dead:
        print("  note: constant, carrying nothing: " + ", ".join(dead))
    print("  wrote %s" % folder)
    return Z


if __name__ == "__main__":
    build()
