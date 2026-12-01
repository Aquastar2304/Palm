"""Build the material for a LABEL AUDIT you do by eye.

    python audit.py            40 manuscripts, 10 per class
    python audit.py 80         80 manuscripts

Nobody has ever measured how often the labels are right.  They come from
keyword-matching Tamil title strings in the EAP catalogue, and if that rule is
only 85% accurate then roughly 0.58 may be close to the ceiling and no model
will move it.  That single number changes what every other result means, and
it costs one afternoon rather than one GPU-night.

This script cannot do the audit - it needs someone who reads Tamil.  What it
does is make the audit fast: it samples manuscripts evenly across the four
classes, writes a contact sheet image for each (several leaves stacked so you
can see layout at a glance), and an audit.csv with the title string the label
was derived from and two empty columns to fill in.

    results/label_audit/<class>__<source>.jpg
    results/label_audit/audit.csv

Fill in `correct` with y or n, and `true_class` where it is n.  Then:

    accuracy of the keyword rule = (count of y) / (rows filled in)

Report that number alongside every model score.
"""
import csv, os, random, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "results", "label_audit")

SHEET_W = 1100          # contact sheet width in pixels
PER_SHEET = 6           # leaves per sheet
PAD = 6


def build(n_per_class=10, say=print, seed=0):
    from PIL import Image, ImageDraw
    import pipeline

    man = pipeline.load_manifest()
    byc = pipeline.crop_groups(man)
    rels = list(byc.keys())
    _, _, yc, gc, classes = pipeline.load_labels()

    # group crops by manuscript
    by_ms = {}
    for j, rel in enumerate(rels):
        by_ms.setdefault(int(gc[j]), []).append((rel, int(yc[j])))

    by_class = {}
    for mid, items in by_ms.items():
        by_class.setdefault(items[0][1], []).append(mid)

    rng = random.Random(seed)
    picked = []
    for cls_id in sorted(by_class):
        ms = sorted(by_class[cls_id])
        rng.shuffle(ms)
        picked += [(cls_id, m) for m in ms[:n_per_class]]

    os.makedirs(OUT, exist_ok=True)
    rows = []
    say("  {} manuscripts, {} per class -> {}".format(
        len(picked), n_per_class, OUT))

    for k, (cls_id, mid) in enumerate(picked, 1):
        items = by_ms[mid]
        cls = classes[cls_id]
        source = items[0][0].split("/")[2]
        # the title is the filename; it is Tamil, and it is what the keyword
        # rule actually matched on, so it goes in the CSV verbatim
        title = os.path.splitext(os.path.basename(items[0][0]))[0]

        sel = items[:PER_SHEET] if len(items) <= PER_SHEET else [
            items[i * (len(items) - 1) // (PER_SHEET - 1)]
            for i in range(PER_SHEET)]

        tiles, total_h = [], 26
        for rel, _ in sel:
            p = os.path.join(pipeline.DATA, rel.replace("/", os.sep))
            try:
                with Image.open(p) as im:
                    im = im.convert("RGB")
                    w, h = im.size
                    nh = max(1, int(h * SHEET_W / float(w)))
                    tiles.append(im.resize((SHEET_W, nh), Image.BILINEAR))
                    total_h += nh + PAD
            except Exception as e:
                say("    !! {}: {}".format(rel[-50:], e))

        if not tiles:
            continue
        sheet = Image.new("RGB", (SHEET_W, total_h), (255, 255, 255))
        d = ImageDraw.Draw(sheet)
        d.text((6, 7), "{}   {}   {} leaves   (label says: {})".format(
            source, "#%d" % mid, len(items), cls), fill=(0, 0, 0))
        y = 26
        for t in tiles:
            sheet.paste(t, (0, y))
            y += t.size[1] + PAD

        name = "{}__{}.jpg".format(cls, source)
        sheet.save(os.path.join(OUT, name), quality=82)
        rows.append({"sheet": name, "source": source, "manuscript_id": mid,
                     "label": cls, "n_crops": len(items), "title": title,
                     "correct": "", "true_class": "", "notes": ""})
        if k % 10 == 0 or k == len(picked):
            say("    {}/{} sheets".format(k, len(picked)))

    cols = ["sheet", "source", "manuscript_id", "label", "n_crops", "title",
            "correct", "true_class", "notes"]
    with open(os.path.join(OUT, "audit.csv"), "w", newline="",
              encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, cols)
        w.writeheader()
        w.writerows(rows)

    say("  {} sheets + audit.csv written".format(len(rows)))
    say("  Open each .jpg, read the title in audit.csv, put y or n in")
    say("  'correct'.  The share of y is the accuracy of the label rule, and")
    say("  it is the ceiling every model in this project is measured against.")
    return rows


if __name__ == "__main__":
    n = int(sys.argv[1]) // 4 if len(sys.argv) > 1 else 10
    build(n_per_class=max(1, n))
