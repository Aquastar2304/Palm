# -*- coding: utf-8 -*-
"""Merge data/crops (original 40/class) with data/crops_v3 (new 75/class).

Writes a complete, self-consistent dataset into data_merged/ and leaves the
original data/ untouched, so the existing 4-class export and every cached
Xtiles.npy stay valid.

The new crops are tiled with palm_v2's own tile_boxes/informative_tiles at the
same OVERLAP, MIN_STD and MAX_TILES as the originals, so a tile means the same
thing on both halves.

Ayurveda is dropped here rather than at evaluation time: this is a 3-class
dataset, so classes.json has three entries and the labels are already 0/1/2.

    python merge_v3.py
"""
import os, sys, csv, json, collections
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(PROJ, 'scripts'))
import palm_v2
sys.stdout.reconfigure(encoding='utf-8')

DATA = os.path.join(HERE, 'data')
OUT = os.path.join(HERE, 'data_merged')
CLASSES = ['Tantra', 'astrology', 'literature']
Image.MAX_IMAGE_PIXELS = None


def old_rows():
    """Original manifest rows, minus ayurveda, with paths kept relative."""
    out = []
    with open(os.path.join(DATA, 'tiles_manifest.csv'), encoding='utf-8') as f:
        for r in csv.DictReader(f):
            if r['cls'] not in CLASSES:
                continue
            out.append((r['path'], r['cls'], r['source'],
                        int(r['x0']), int(r['y0']), int(r['x1']), int(r['y1'])))
    return out


def new_rows():
    """Tile every crops_v3 image exactly as palm_v2 tiled the originals."""
    root = os.path.join(DATA, 'crops_v3')
    out, skipped = [], 0
    for cls in CLASSES:
        cdir = os.path.join(root, cls)
        if not os.path.isdir(cdir):
            continue
        for src in sorted(os.listdir(cdir)):
            sdir = os.path.join(cdir, src)
            if not os.path.isdir(sdir):
                continue
            for fn in sorted(os.listdir(sdir)):
                if not fn.lower().endswith('.jpg'):
                    continue
                p = os.path.join(sdir, fn)
                try:
                    im = Image.open(p)
                    boxes = palm_v2.informative_tiles(
                        im, palm_v2.tile_boxes(*im.size))[:palm_v2.MAX_TILES]
                except Exception:
                    skipped += 1
                    continue
                if not boxes:
                    skipped += 1
                    continue
                rel = 'crops_v3/%s/%s/%s' % (cls, src, fn)
                for b in boxes:
                    out.append((rel, cls, src, b[0], b[1], b[2], b[3]))
    return out, skipped


def main():
    os.makedirs(OUT, exist_ok=True)
    old = old_rows()
    print('old tiles (3 classes) : %d' % len(old))
    new, skipped = new_rows()
    print('new tiles             : %d  (%d images gave no usable tile)'
          % (len(new), skipped))

    rows = old + new
    cidx = {c: i for i, c in enumerate(CLASSES)}

    # manuscript id -> group number, stable and sorted
    srcs = sorted({r[2] for r in rows})
    gidx = {s: i for i, s in enumerate(srcs)}
    print('manuscripts           : %d' % len(srcs))

    with open(os.path.join(OUT, 'tiles_manifest.csv'), 'w', newline='',
              encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['row', 'path', 'cls', 'source', 'x0', 'y0', 'x1', 'y1'])
        for i, r in enumerate(rows):
            w.writerow([i, r[0], r[1], r[2], r[3], r[4], r[5], r[6]])

    y = np.array([cidx[r[1]] for r in rows], dtype=np.int64)
    g = np.array([gidx[r[2]] for r in rows], dtype=np.int64)
    np.save(os.path.join(OUT, 'y.npy'), y)
    np.save(os.path.join(OUT, 'groups.npy'), g)

    # crop level, in first-appearance order - the order pipeline.crop_groups uses
    order = collections.OrderedDict()
    for i, r in enumerate(rows):
        order.setdefault(r[0], i)
    yc = np.array([y[i] for i in order.values()], dtype=np.int64)
    gc = np.array([g[i] for i in order.values()], dtype=np.int64)
    np.save(os.path.join(OUT, 'ycrop.npy'), yc)
    np.save(os.path.join(OUT, 'gcrop.npy'), gc)

    with open(os.path.join(OUT, 'classes.json'), 'w', encoding='utf-8') as f:
        json.dump(CLASSES, f, indent=1)

    # crops/ and crops_v3/ live under data/, so point there without copying
    for name in ('crops', 'crops_v3'):
        link = os.path.join(OUT, name)
        if os.path.exists(link):
            continue
        target = os.path.join(DATA, name)
        rc = os.system('cmd /c mklink /J "%s" "%s" >nul 2>&1' % (link, target))
        print('junction %-9s %s' % (name, 'ok' if rc == 0 else 'FAILED rc=%d' % rc))

    print()
    print('tiles  %d   crops %d   manuscripts %d'
          % (len(rows), len(order), len(srcs)))
    for i, c in enumerate(CLASSES):
        print('  %-11s %5d tiles  %4d crops  %3d manuscripts'
              % (c, int((y == i).sum()), int((yc == i).sum()),
                 len({r[2] for r in rows if r[1] == c})))
    print()
    print('written to %s' % OUT)
    print('use it with:  set PALM_DATA=%s' % OUT)


if __name__ == '__main__':
    main()
