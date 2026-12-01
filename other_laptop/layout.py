"""Hand-written LAYOUT features - the thing a frozen ImageNet backbone misses.

    python layout.py            builds backbones/layout/Xcrop.npy

WHY THIS EXISTS

Every backbone tried so far describes a tile by its *texture*: what the leaf
surface and the ink strokes look like close up.  But the four domains are
supposed to differ in their *structure*:

    astrology    ruled grids - horoscope squares, tabular cells
    Tantra       yantra geometry - diagonals, radial symmetry, diagrams
    ayurveda     recipe/list structure - short broken lines, headings
    literature   dense uniform running text, highly regular line spacing

A 224x224 thumbnail of a 338px tile keeps the texture and throws much of that
structure away.  The DINOv2 confusion matrix is consistent with this: the one
class it reads best is literature (F1 0.68), which is exactly the class whose
signature IS global texture - uniform dense script.  Astrology, which ought to
be the most structurally obvious of the four, only reaches 0.55.

So this module measures structure directly, on the FULL crop rather than on
tiles, with about two dozen interpretable numbers: how much ink there is, how
big the characters are, how regularly the text lines repeat, whether there are
long ruled lines, how much vertical whitespace splits the page into columns,
and which way the strokes point (diagonal energy is the yantra signature).

It is deliberately low-dimensional.  26 numbers cannot beat 1536 DINOv2
dimensions on their own, and are not meant to - they are meant to be
ORTHOGONAL to them, so the fusion stage can use both.  build_fusion()
L2-normalises each block separately, so these 26 numbers carry the same total
weight as DINOv2's 1536.

NO NEW DEPENDENCIES: numpy, scipy.ndimage and Pillow only.  There is no
OpenCV or scikit-image on this machine, so Otsu's threshold is implemented
here directly.

A NOTE ON STANDARDISATION

The features have wildly different units (a fraction, a count per kilopixel, a
pixel ratio), so they are z-scored before saving or LDA and SVC would be
dominated by whichever happens to have the largest numbers.  The mean and
standard deviation are computed over ALL crops rather than inside each CV
fold.  That is a mild and deliberate compromise: it uses no label information
whatsoever, so it cannot manufacture class separation, but it is worth knowing
about before quoting a number to three decimal places.
"""
import json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# Crops are long thin strips - median 3150 x 351, aspect ratio about 9:1,
# because that is the shape of a palm leaf.  Capping the LONG side would crush
# a 351-pixel-tall strip to 100 pixels and destroy the line structure this
# module exists to measure, so the limit is a total PIXEL BUDGET instead.  At
# 1.5 M pixels the median crop is not downscaled at all.
PIXEL_BUDGET = 1_500_000
MIN_CC_AREA = 8         # smaller connected components are photographic noise

NAMES = [
    "ink_frac",          # how much of the leaf is ink
    "cc_per_kpx",        # character-ish blobs per 1000 pixels
    "cc_h_med", "cc_h_std", "cc_h_p90",      # character height, relative to H
    "cc_w_med", "cc_aspect_med", "cc_area_med",
    "n_lines_per_kH",    # text lines per 1000 rows
    "line_spacing_med",  # median gap between line centres, relative to H
    "line_spacing_cv",   # its coefficient of variation - LOW means regular
    "row_periodicity",   # autocorrelation peak of the row profile
    "col_cv",            # variance of the column profile
    "col_gap_frac",      # fraction of columns that are nearly empty
    "hrule_frac",        # fraction of rows that are a long horizontal rule
    "vrule_frac",        # fraction of columns that are a long vertical rule
    "grid_cv",           # ink variation across a 4x4 grid of the page
    "ori_0", "ori_1", "ori_2", "ori_3",      # gradient orientation histogram
    "ori_4", "ori_5", "ori_6", "ori_7",
    "ori_entropy",       # flat histogram = no dominant stroke direction
]
# NOT included: the crop's own width/height ratio.  It was the single most
# "informative" feature a tree could find, which is exactly the problem - it
# describes how the leaf was photographed and cropped, not what is written on
# it, and it partly encodes which archive the image came from.  Removing it
# RAISED source macro-F1 from 0.4669 to 0.4878, so it was costing accuracy as
# well as meaning.


# --------------------------------------------------------------------------
def otsu(gray):
    """Otsu's threshold, implemented here because skimage is not installed."""
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    p = hist / max(gray.size, 1)
    omega = np.cumsum(p)
    mu = np.cumsum(p * np.arange(256))
    mu_t = mu[-1]
    denom = omega * (1.0 - omega)
    denom[denom <= 0] = 1e-12
    sigma_b = (mu_t * omega - mu) ** 2 / denom
    return int(np.argmax(sigma_b))


def _runs(mask):
    """Start/stop indices of each True run in a 1-D boolean array."""
    d = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def features_for(path):
    """26 layout numbers for one crop.  Returns None if the image is unusable."""
    from PIL import Image
    from scipy import ndimage

    with Image.open(path) as im:
        im = im.convert("L")
        w0, h0 = im.size
        px = float(w0) * float(h0)
        if px > PIXEL_BUDGET:
            sc = (PIXEL_BUDGET / px) ** 0.5
            im = im.resize((max(1, int(w0 * sc)), max(1, int(h0 * sc))),
                           Image.BILINEAR)
        g = np.asarray(im, dtype=np.uint8)

    H, W = g.shape
    if H < 16 or W < 16:
        return None

    ink = g <= otsu(g)
    f = [float(ink.mean())]

    # ---- connected components: character size statistics -----------------
    lab, n = ndimage.label(ink)
    if n > 0:
        areas = np.asarray(ndimage.sum(ink, lab, np.arange(1, n + 1)))
        keep = np.flatnonzero(areas >= MIN_CC_AREA)
        objs = ndimage.find_objects(lab)
        if keep.size:
            hs = np.array([objs[i][0].stop - objs[i][0].start for i in keep],
                          dtype=np.float64) / H
            ws = np.array([objs[i][1].stop - objs[i][1].start for i in keep],
                          dtype=np.float64) / W
            ar = areas[keep] / float(H * W)
            f += [keep.size / (H * W / 1000.0),
                  float(np.median(hs)), float(hs.std()),
                  float(np.percentile(hs, 90)),
                  float(np.median(ws)),
                  float(np.median(ws / np.maximum(hs, 1e-9))),
                  float(np.median(ar))]
        else:
            f += [0.0] * 7
    else:
        f += [0.0] * 7

    # ---- horizontal projection profile: text lines and their regularity --
    row = ink.sum(axis=1).astype(np.float64) / W
    k = max(3, H // 200)
    ker = np.ones(k) / k
    rs = np.convolve(row, ker, mode="same")
    lines = rs > max(rs.mean(), 1e-6)
    a, b = _runs(lines)
    if a.size >= 2:
        centres = (a + b) / 2.0
        gaps = np.diff(centres) / H
        f += [a.size / (H / 1000.0),
              float(np.median(gaps)),
              float(gaps.std() / (gaps.mean() + 1e-9))]
    else:
        f += [a.size / (H / 1000.0), 0.0, 0.0]

    r = row - row.mean()
    ac = np.correlate(r, r, mode="full")[H - 1:]
    ac = ac / (ac[0] + 1e-12)
    lo, hi = 3, max(4, H // 2)
    f.append(float(ac[lo:hi].max()) if hi > lo else 0.0)

    # ---- vertical profile: columns, and long ruled lines -----------------
    col = ink.sum(axis=0).astype(np.float64) / H
    f += [float(col.std() / (col.mean() + 1e-9)),
          float((col < 0.25 * (np.median(col) + 1e-9)).mean()),
          float((row > 0.60).mean()),          # a long horizontal rule
          float((col > 0.60).mean())]          # a long vertical rule

    # ---- how unevenly the ink is spread over the page --------------------
    hh, ww = H // 4, W // 4
    if hh > 0 and ww > 0:
        blk = ink[:hh * 4, :ww * 4].reshape(4, hh, 4, ww).mean(axis=(1, 3))
        f.append(float(blk.std() / (blk.mean() + 1e-9)))
    else:
        f.append(0.0)

    # ---- stroke orientation: diagonals are the yantra signature ----------
    gf = g.astype(np.float32)
    gy, gx = np.gradient(gf)
    mag = np.hypot(gx, gy)
    strong = mag > (mag.mean() + mag.std())
    if strong.sum() > 32:
        ang = np.arctan2(gy[strong], gx[strong]) % np.pi
        h8 = np.histogram(ang, bins=8, range=(0.0, np.pi))[0].astype(np.float64)
        h8 /= h8.sum()
    else:
        h8 = np.full(8, 0.125)
    f += [float(v) for v in h8]
    f.append(float(-(h8 * np.log(h8 + 1e-12)).sum()))

    out = np.asarray(f, dtype=np.float32)
    if out.size != len(NAMES):
        raise RuntimeError("produced {} features, NAMES has {}".format(
            out.size, len(NAMES)))
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def _one(rel):
    """Worker entry point.  Must stay module level: Windows spawns workers."""
    import pipeline
    p = os.path.join(pipeline.DATA, rel.replace("/", os.sep))
    try:
        v = features_for(p)
        return (rel, v if v is not None else None, "")
    except Exception as e:
        return (rel, None, "{}: {}".format(type(e).__name__, e))


# --------------------------------------------------------------------------
def build(workers=None, say=print):
    import pipeline

    man = pipeline.load_manifest()
    byc = pipeline.crop_groups(man)
    rels = list(byc.keys())
    _, _, yc, gc, _ = pipeline.load_labels()
    if len(rels) != len(yc):
        raise RuntimeError("crop count {} != ycrop {}".format(len(rels),
                                                              len(yc)))

    if workers is None:
        workers = min(6, max(1, (os.cpu_count() or 4) - 2))
    say("  {} crops, {} features each, {} worker(s)".format(
        len(rels), len(NAMES), workers))

    t0 = time.time()
    results = {}
    failed = []

    if workers > 1:
        import multiprocessing as mp
        with mp.Pool(workers) as pool:
            for i, (rel, v, err) in enumerate(
                    pool.imap(_one, rels, chunksize=16), 1):
                if v is None:
                    failed.append((rel, err))
                else:
                    results[rel] = v
                if i % 500 == 0 or i == len(rels):
                    el = time.time() - t0
                    say("    {:>5}/{}   {:.0f} crops/s   {:.1f} min elapsed"
                        .format(i, len(rels), i / max(el, 1e-9), el / 60))
    else:
        for i, rel in enumerate(rels, 1):
            rel, v, err = _one(rel)
            if v is None:
                failed.append((rel, err))
            else:
                results[rel] = v
            if i % 500 == 0 or i == len(rels):
                say("    {:>5}/{}".format(i, len(rels)))

    if failed:
        say("  !! {} crop(s) failed, filled with zeros. First few:".format(
            len(failed)))
        for rel, err in failed[:3]:
            say("     {}  {}".format(rel[-60:], err))

    X = np.zeros((len(rels), len(NAMES)), dtype=np.float32)
    for j, rel in enumerate(rels):
        v = results.get(rel)
        if v is not None:
            X[j] = v

    # z-score: see the note at the top of this file about why it is global
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd < 1e-6] = 1.0
    Z = ((X - mu) / sd).astype(np.float32)
    if not np.isfinite(Z).all():
        raise RuntimeError("standardised layout features contain NaN or inf")

    folder = os.path.join(pipeline.BACKBONE_DIR, "layout")
    os.makedirs(folder, exist_ok=True)
    np.save(os.path.join(folder, "Xcrop.npy"), Z)
    with open(os.path.join(folder, "feature_names.json"), "w",
              encoding="utf-8") as fh:
        json.dump(NAMES, fh, indent=2)
    with open(os.path.join(folder, "meta.json"), "w", encoding="utf-8") as fh:
        json.dump({"dim": int(Z.shape[1]), "crops": int(Z.shape[0]),
                   "failed": len(failed), "pixel_budget": PIXEL_BUDGET,
                   "built": time.strftime("%Y-%m-%d %H:%M:%S")}, fh, indent=2)

    say("  layout -> {}  in {:.1f} min".format(Z.shape,
                                               (time.time() - t0) / 60))
    dead = [NAMES[i] for i in range(len(NAMES)) if X[:, i].std() < 1e-6]
    if dead:
        say("  note: these features are constant and carry nothing: "
            + ", ".join(dead))
    return Z


if __name__ == "__main__":
    build()
