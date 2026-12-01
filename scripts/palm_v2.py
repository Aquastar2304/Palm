"""
Project Palm v2 — leaf cropping for the New Dataset (EAP, Tamil).

    python palm_v2.py manifest   # enumerate class/source/images
    python palm_v2.py probe      # detect on a random sample, write contact sheets
    python palm_v2.py crop       # crop every leaf -> features_v2/crops/<cls>/<source>/
    python palm_v2.py sheets     # contact sheets of the finished crops

Why a separate file from palm.py: this dataset photographs a colour calibration
chart and/or a ruler in nearly EVERY frame, not just the first.  palm.py's
detector scores a saturated blob highly and boxes the chart instead of the leaf
on roughly a third of these images.  The detector here rejects charts by hue
purity: palm leaf is a narrow tan/ochre hue band, a Tiffen chart is not.
"""

import csv, random, sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

# ================================================================= CONFIG
ROOT = Path(r"C:\Users\sohan\OneDrive\Documents\Projects\Project Palm\New Dataset")
OUT  = Path(r"C:\Users\sohan\OneDrive\Documents\Projects\Project Palm\alexnet\features_v2")

# top-level dirs that are staging leftovers from the build script, not classes
NOT_CLASSES = {"__pycache__", "EAP6891412", "EAP6892742"}

IMG_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
CROP_QUALITY = 92
PROBE_N = 120
Image.MAX_IMAGE_PIXELS = None

# ---- detector tuning ---------------------------------------------------
WORK_MAX   = 1000   # longest side used for detection (box is scaled back up)
HUE_LO, HUE_HI = 4, 46      # PIL hue 0-255; tan/ochre/brown palm leaf
LEAF_S_MIN = 32
LEAF_V_MIN = 52
ROW_FRAC   = 0.12   # a row joins a band if this fraction of it is leaf-ish
COL_FRAC   = 0.08
GAP_MERGE  = 0.02   # merge bands separated by < this fraction of height
MIN_PURITY = 0.62   # saturated px inside box that must be in the tan band
PAD        = 0.012  # pad the final box by this fraction of its size
ADAPT_COVER = 0.45  # mask this large => background shares the leaf's hue
MAX_H_FRAC  = 0.72  # a box taller than this is the whole frame, not a leaf


# ================================================================= detector
def _hsv(img, max_side=WORK_MAX):
    w, h = img.size
    s = min(1.0, max_side / max(w, h))
    im = img if s == 1.0 else img.resize((max(1, int(w * s)), max(1, int(h * s))),
                                         Image.BILINEAR)
    a = np.asarray(im.convert("HSV"))
    return (a[:, :, 0].astype(np.int16), a[:, :, 1].astype(np.int16),
            a[:, :, 2].astype(np.int16), s)


def _bands(rowfrac, h, thr=ROW_FRAC, gap=GAP_MERGE):
    """Contiguous row runs above thr, merging runs separated by a small gap."""
    on = rowfrac >= thr
    runs, i = [], 0
    while i < h:
        if on[i]:
            j = i
            while j + 1 < h and on[j + 1]:
                j += 1
            runs.append([i, j])
            i = j + 1
        else:
            i += 1
    if not runs:
        return []
    merged = [runs[0]]
    for a, b in runs[1:]:
        if a - merged[-1][1] <= max(2, int(h * gap)):
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return merged


def _purity(H, S, box):
    """Fraction of saturated pixels inside box whose hue is tan/ochre.

    A palm leaf is ~1.0 here.  A Tiffen colour chart carries blue, cyan, green,
    magenta and grey patches and lands far lower; a ruler likewise.  This is the
    single discriminator that makes the new dataset workable.
    """
    x0, y0, x1, y1 = box
    s = S[y0:y1, x0:x1]
    hh = H[y0:y1, x0:x1]
    sel = s > 60
    n = int(sel.sum())
    if n < 50:
        return 0.0
    tan = int(((hh >= HUE_LO) & (hh <= HUE_HI) & sel).sum())
    return tan / n


def _otsu(vals):
    """Otsu threshold over a 1-D array of 0-255 values."""
    hist = np.bincount(np.clip(vals, 0, 255).astype(np.uint8), minlength=256).astype(float)
    tot = hist.sum()
    if tot == 0:
        return 128
    om = np.cumsum(hist)
    mu = np.cumsum(hist * np.arange(256))
    den = om * (tot - om)
    den[den == 0] = 1.0
    return int(np.argmax((mu[-1] * om - tot * mu) ** 2 / den))


def _score(H, S, V, mask, box, h):
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    if bw < 40 or bh < 12:
        return -1.0, 0.0
    if bh / h > MAX_H_FRAC:
        return -1.0, 0.0          # whole frame: background shares leaf hue
    pur = _purity(H, S, box)
    if pur < MIN_PURITY:
        return -1.0, pur                      # chart / ruler / backdrop

    ar = bw / bh
    s_ar = 1.0 if 2.5 <= ar <= 22 else max(0.0, 1 - abs(np.log(ar / 6.0)) / 2.2)
    hf = bh / h
    s_hf = 1.0 if hf <= 0.40 else max(0.0, 1 - (hf - 0.40) / 0.35)
    fill = float(mask[y0:y1, x0:x1].mean())           # box actually full of leaf
    s_ink = min(1.0, float(V[y0:y1, x0:x1].std()) / 60.0)   # writing -> texture
    # leaf sits above the chart in this collection; weak tiebreak only
    s_top = 1.0 - 0.25 * ((y0 + y1) / 2.0) / h
    return (2.2 * pur + 1.4 * s_ar + 1.0 * s_hf + 1.2 * fill
            + 0.8 * s_ink + 0.6 * s_top), pur


def find_leaf(img):
    """Return (box_fullres, info). Raises ValueError when nothing qualifies."""
    H, S, V, sc = _hsv(img)
    h, w = H.shape
    hue_ok = (H >= HUE_LO) & (H <= HUE_HI) & (V >= LEAF_V_MIN)
    mask = hue_ok & (S >= LEAF_S_MIN)

    # Some collections photograph the leaf on cream cloth whose hue is the
    # leaf's own (EAP106313: background H~36-42, S~50).  The fixed saturation
    # floor then marks ~97% of the frame and the "leaf" becomes the whole
    # image.  Detect that by coverage and re-split saturation with Otsu, which
    # separates the golden leaf from the paler cloth.
    if mask.mean() > ADAPT_COVER and hue_ok.any():
        t = max(LEAF_S_MIN, _otsu(S[hue_ok]))
        adapted = hue_ok & (S >= t)
        if adapted.mean() > 0.002:
            mask = adapted

    cands = []
    for y0, y1 in _bands(mask.mean(axis=1), h):
        sub = mask[y0:y1 + 1]
        cols = np.where(sub.mean(axis=0) >= COL_FRAC)[0]
        if cols.size == 0:
            continue
        box = (int(cols[0]), int(y0), int(cols[-1]) + 1, int(y1) + 1)
        s, pur = _score(H, S, V, mask, box, h)
        cands.append((s, pur, box))

    cands = [c for c in cands if c[0] > 0]
    if not cands:
        raise ValueError("no plausible leaf found")
    s, pur, box = max(cands, key=lambda c: c[0])

    x0, y0, x1, y1 = box
    px, py = int((x1 - x0) * PAD), int((y1 - y0) * PAD)
    x0, y0 = max(0, x0 - px), max(0, y0 - py)
    x1, y1 = min(w, x1 + px), min(h, y1 + py)
    inv = 1.0 / sc
    full = (int(x0 * inv), int(y0 * inv), int(x1 * inv), int(y1 * inv))
    info = dict(score=round(s, 2), purity=round(pur, 3),
                h_frac=round((y1 - y0) / h, 3),
                ar=round((x1 - x0) / max(1, y1 - y0), 2),
                n_bands=len(cands))
    return full, info


# ================================================================= tiling
OVERLAP   = 0.5     # tile stride as a fraction of the tile side
MAX_TILES = 40      # hard cap per crop (longest leaves give ~38)
MIN_STD   = 6.0     # drop tiles flatter than this (blank leaf, no ink)
IMG_BATCH = 8       # crops per DataLoader batch, not tiles
WORKERS   = 4       # set 0 if Windows multiprocessing complains


def tile_boxes(w, h, overlap=OVERLAP):
    """Square tiles of side=min(w,h) sliding along the long axis."""
    side = min(w, h)
    L = max(w, h)
    if L == side:
        return [(0, 0, w, h)]
    stride = max(1, int(side * (1 - overlap)))
    st = list(range(0, L - side + 1, stride))
    if st[-1] != L - side:
        st.append(L - side)
    return [(s, 0, s + side, h) for s in st] if w >= h \
        else [(0, s, w, s + side) for s in st]


def informative_tiles(leaf, tiles, min_std=MIN_STD):
    g = np.asarray(leaf.convert("L"), dtype=np.float32)
    return [t for t in tiles if g[t[1]:t[3], t[0]:t[2]].std() >= min_std]


# ================================================================= manifest
def iter_images():
    for cls in sorted(d.name for d in ROOT.iterdir()
                      if d.is_dir() and d.name not in NOT_CLASSES):
        for sub in sorted(d for d in (ROOT / cls).iterdir() if d.is_dir()):
            imgs = sorted(p for p in sub.iterdir() if p.suffix.lower() in IMG_EXTS)
            if imgs:
                yield cls, sub.name, imgs


def build_manifest():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, per = [], defaultdict(set)
    for cls, src, imgs in iter_images():
        for p in imgs:
            rows.append({"path": str(p), "cls": cls, "source": src})
        per[cls].add(src)
    with open(OUT / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["path", "cls", "source"])
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} images")
    print("per class :", dict(Counter(r["cls"] for r in rows)))
    print("sources   :", {c: len(s) for c, s in sorted(per.items())})
    print("\nnext:  python palm_v2.py probe")


# ================================================================= sheets util
def _sheet(items, outfile, title, cols=4, tw=430):
    ths = []
    for im, lab in items:
        r = tw / im.size[0]
        ths.append((im.resize((tw, max(1, int(im.size[1] * r)))), lab))
    if not ths:
        return
    pad, lab_h = 8, 20
    rows = (len(ths) + cols - 1) // cols
    rh = [0] * rows
    for i, (t, _) in enumerate(ths):
        rh[i // cols] = max(rh[i // cols], t.size[1])
    cv = Image.new("RGB", (cols * (tw + pad) + pad,
                           sum(r + lab_h + pad for r in rh) + pad + 26),
                   (248, 248, 248))
    d = ImageDraw.Draw(cv)
    d.text((pad, 7), title, fill=(0, 0, 0))
    y = 26
    for r in range(rows):
        for c in range(cols):
            i = r * cols + c
            if i >= len(ths):
                break
            t, lab = ths[i]
            x = pad + c * (tw + pad)
            cv.paste(t, (x, y))
            d.text((x, y + rh[r] + 3), lab[:72], fill=(20, 20, 20))
        y += rh[r] + lab_h + pad
    cv.save(outfile, quality=86)
    print("  ->", outfile.name)


# ================================================================= probe
def probe():
    rows = list(csv.DictReader(open(OUT / "manifest.csv", encoding="utf-8")))
    random.seed(7)
    sample = random.sample(rows, min(PROBE_N, len(rows)))
    dump = OUT / "probe"
    dump.mkdir(parents=True, exist_ok=True)

    ok, fail, stats = [], [], []
    for r in sample:
        try:
            img = Image.open(r["path"]).convert("RGB")
            box, info = find_leaf(img)
            stats.append(info)
            v = img.copy()
            ImageDraw.Draw(v).rectangle(box, outline=(255, 0, 0),
                                        width=max(6, img.size[0] // 260))
            ok.append((v, f"{r['cls']}/{r['source']}  pur={info['purity']} "
                          f"ar={info['ar']} hf={info['h_frac']}"))
        except Exception as e:
            fail.append((Image.open(r["path"]).convert("RGB"),
                         f"FAIL {r['cls']}/{r['source']} {e}"))

    for i in range(0, len(ok), 16):
        _sheet(ok[i:i + 16], dump / f"probe_{i // 16:02d}.jpg",
               f"detected {i}-{i + len(ok[i:i + 16])} of {len(ok)}")
    if fail:
        _sheet(fail[:16], dump / "probe_FAIL.jpg", f"{len(fail)} failures")

    n = len(sample)
    print(f"\nsampled {n}: detected {len(ok)}, failed {len(fail)} "
          f"({len(fail) / n:.1%})")
    if stats:
        pur = np.array([s["purity"] for s in stats])
        ar = np.array([s["ar"] for s in stats])
        hf = np.array([s["h_frac"] for s in stats])
        print(f"purity  p10/50/90 : {np.percentile(pur, [10, 50, 90]).round(3)}")
        print(f"aspect  p10/50/90 : {np.percentile(ar, [10, 50, 90]).round(1)}")
        print(f"h_frac  p10/50/90 : {np.percentile(hf, [10, 50, 90]).round(3)}")
        print("suspicious boxes (hf>0.5 or ar<2): "
              f"{int((hf > 0.5).sum() + (ar < 2.0).sum())}")
    print(f"\nsheets in {dump}  — eyeball them before running crop")


# ================================================================= crop
def crop_all():
    rows = list(csv.DictReader(open(OUT / "manifest.csv", encoding="utf-8")))
    root = OUT / "crops"
    root.mkdir(parents=True, exist_ok=True)
    out_rows, fails, per = [], [], Counter()

    for i, r in enumerate(rows):
        src = r["source"]
        d = root / r["cls"] / src
        d.mkdir(parents=True, exist_ok=True)
        dest = d / (Path(r["path"]).stem + ".jpg")
        try:
            if not dest.exists():          # resumable; never clobber hand edits
                img = Image.open(r["path"]).convert("RGB")
                box, _ = find_leaf(img)
                img.crop(box).save(dest, quality=CROP_QUALITY)
            out_rows.append({"path": str(dest), "cls": r["cls"], "source": src})
            per[r["cls"]] += 1
        except Exception as e:
            fails.append((r["path"], repr(e)))
        if i % 250 == 0:
            print(f"  {i}/{len(rows)}  ok={len(out_rows)} fail={len(fails)}",
                  flush=True)

    with open(OUT / "crops_manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["path", "cls", "source"])
        w.writeheader()
        w.writerows(out_rows)
    with open(OUT / "crop_failures.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["path", "error"], *fails])

    print(f"\n{len(out_rows)} crops written, {len(fails)} failed")
    print("per class :", dict(per))
    print(f"crops in {root}")
    print("next:  python palm_v2.py sheets")


# ================================================================= sheets
def sheets():
    rows = list(csv.DictReader(open(OUT / "crops_manifest.csv", encoding="utf-8")))
    dump = OUT / "crop_sheets"
    dump.mkdir(parents=True, exist_ok=True)
    random.seed(11)
    by = defaultdict(list)
    for r in rows:
        by[r["cls"]].append(r)
    for cls, rs in sorted(by.items()):
        items = []
        for r in random.sample(rs, min(16, len(rs))):
            try:
                items.append((Image.open(r["path"]).convert("RGB"),
                              f"{r['source']}/{Path(r['path']).name}"))
            except Exception:
                pass
        _sheet(items, dump / f"crops_{cls}.jpg", f"{cls} — 16 random crops", cols=2)
    print(f"sheets in {dump}")


# ================================================================= features
_PREP = None


def _prep():
    global _PREP
    if _PREP is None:
        from torchvision import transforms
        _PREP = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225])])
    return _PREP


class TileSet:
    """Map-style dataset over already-cropped leaves.  Not a torch Dataset
    subclass so the non-ML commands never import torch."""

    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        import torch
        r = self.rows[i]
        try:
            leaf = Image.open(r["path"]).convert("RGB")
            bs = informative_tiles(leaf, tile_boxes(*leaf.size))[:MAX_TILES]
            if not bs:
                return torch.empty(0, 3, 224, 224), r, [], "no informative tiles"
            p = _prep()
            return torch.stack([p(leaf.crop(b)) for b in bs]), r, bs, ""
        except Exception as e:
            return torch.empty(0, 3, 224, 224), r, [], repr(e)


def _collate(b):
    return b


def crops_on_disk():
    """Walk the crop tree rather than trusting manifest paths: the Tamil
    filenames drift between NFC/NFD on this filesystem."""
    rows = []
    root = OUT / "crops"
    for cdir in sorted(d for d in root.iterdir() if d.is_dir()):
        for sdir in sorted(d for d in cdir.iterdir() if d.is_dir()):
            for p in sorted(sdir.iterdir()):
                if p.suffix.lower() in IMG_EXTS:
                    rows.append({"path": str(p), "cls": cdir.name,
                                 "source": sdir.name})
    return rows


def features():
    import json
    import torch, torch.nn as nn
    from torch.utils.data import DataLoader
    from torchvision import models

    rows = crops_on_disk()
    with open(OUT / "crops_manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["path", "cls", "source"])
        w.writeheader()
        w.writerows(rows)

    classes = sorted({r["cls"] for r in rows})
    sources = sorted({r["source"] for r in rows})
    ci = {c: i for i, c in enumerate(classes)}
    si = {s: i for i, s in enumerate(sources)}
    json.dump(classes, open(OUT / "classes.json", "w"), indent=1)
    json.dump(sources, open(OUT / "sources.json", "w"), indent=1)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = models.alexnet(weights=models.AlexNet_Weights.DEFAULT)
    m.classifier = nn.Sequential(*list(m.classifier.children())[:5])   # -> fc7
    m = m.eval().to(dev)
    print(f"device {dev} | crops {len(rows)} | classes {classes} | "
          f"sources {len(sources)}")

    cap = len(rows) * MAX_TILES
    X = np.lib.format.open_memmap(OUT / "X.npy", mode="w+",
                                  dtype=np.float16, shape=(cap, 4096))
    y = np.zeros(cap, np.int16)
    g = np.zeros(cap, np.int32)
    tf = open(OUT / "tiles_manifest.csv", "w", newline="", encoding="utf-8")
    ff = open(OUT / "failed.csv", "w", newline="", encoding="utf-8")
    tw, fw = csv.writer(tf), csv.writer(ff)
    tw.writerow(["row", "path", "cls", "source", "x0", "y0", "x1", "y1"])
    fw.writerow(["path", "error"])

    loader = DataLoader(TileSet(rows), batch_size=IMG_BATCH,
                        num_workers=WORKERS, collate_fn=_collate)
    n = 0
    with torch.no_grad():
        for bi, batch in enumerate(loader):
            for _, r, _, err in batch:
                if err:
                    fw.writerow([r["path"], err])
            good = [b for b in batch if b[0].numel() and not b[3]]
            if not good:
                continue
            cnt = [b[0].shape[0] for b in good]
            f = m(torch.cat([b[0] for b in good]).to(dev))
            f = f.cpu().numpy().astype(np.float16)
            off = 0
            for (_, r, bs, _), k in zip(good, cnt):
                X[n:n + k] = f[off:off + k]
                y[n:n + k] = ci[r["cls"]]
                g[n:n + k] = si[r["source"]]
                for j, b in enumerate(bs):
                    tw.writerow([n + j, r["path"], r["cls"], r["source"], *b])
                n += k
                off += k
            if bi % 25 == 0:
                print(f"  batch {bi}/{len(loader)}  tiles {n:,}", flush=True)

    # Trim the over-allocated memmap.  The mmap must be released before the
    # file can be reopened for writing (Windows: OSError 22), so copy the live
    # rows into RAM, drop the handle, then save.
    X.flush()
    data = np.array(X[:n])
    mm = getattr(X, "_mmap", None)
    del X
    if mm is not None:
        mm.close()
    np.save(OUT / "X.npy", data)
    np.save(OUT / "y.npy", y[:n])
    np.save(OUT / "groups.npy", g[:n])
    tf.close()
    ff.close()
    print(f"\nX = ({n:,}, 4096) float16   classes={classes}")
    print("per-class tiles:",
          {classes[k]: int(v) for k, v in
           zip(*np.unique(y[:n], return_counts=True))})
    print(f"written to {OUT}")


if __name__ == "__main__":
    cmds = {"manifest": build_manifest, "probe": probe,
            "crop": crop_all, "sheets": sheets, "features": features}
    if len(sys.argv) < 2 or sys.argv[1] not in cmds:
        sys.exit(f"usage: python palm_v2.py [{' | '.join(cmds)}]")
    cmds[sys.argv[1]]()
