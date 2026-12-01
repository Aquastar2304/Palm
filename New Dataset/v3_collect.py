# -*- coding: utf-8 -*-
"""Collect the v3 manuscripts: fetch each leaf, score it, and report.

WHY THIS DOES NOT USE dezoomify
-------------------------------
The EAP image service advertises 256x256 tiles, so dezoomify asks for about
126 separate requests to rebuild one 3456x2304 page.  The server answers each
in ~1.5-2s and throttles per client, which is why an overnight run managed
only 0.70 images/min (853 images in 20.3h, 73% of it stalled).

Two measurements changed the design:

  * The server caps any single response at 1200x800, BUT serves a region of
    at most that size at NATIVE resolution - verified pixel-identical to
    dezoomify's output (correlation 1.0000, mean difference 0.20/255).
  * A palm leaf is a thin horizontal band inside the frame, so most of the
    page is background nobody needs.

So: fetch the capped full-page rendition once (1 request), find the leaf on
it with palm_v2's detector, scale the box up, and fetch only the regions that
box covers.  About 4 requests instead of 126, measured at ~10s per page on
uncached pages against dezoomify's ~86s.

Parallel fetching was tested at 1/2/3/4 workers and made no difference
(14.4s, 15.0s, 14.4s, 15.3s) - the server throttles per client, not per
connection - so this stays sequential and polite.

LAYOUT
    crops land in   other_laptop/data/crops_v3/<class>/<shelfmark>/
    kept separate from data/crops so they can be checked before training.

Manuscripts downloaded as full pages by the earlier dezoomify run are still
cropped with palm_v2, so both halves of the dataset end up in one place.

    python v3_collect.py                 # everything
    python v3_collect.py --limit 3       # 3 manuscripts per class
    python v3_collect.py --report-only   # rebuild report + sheets, no network
"""
import os, sys, csv, io, time, argparse, collections
import http.client, urllib.parse, urllib.request, json
import numpy as np
from PIL import Image, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(PROJ, 'scripts'))
import build_dataset as bd      # NOTE: replaces sys.stdout on import,
import palm_v2                  # so reconfigure AFTER it, never wrap it again.
sys.stdout.reconfigure(encoding='utf-8', line_buffering=True)

CSV = os.path.join(HERE, 'collect_v3.csv')
CROPS = os.path.join(PROJ, 'other_laptop', 'data', 'crops_v3')
REPORT = os.path.join(PROJ, 'other_laptop', 'data', 'crops_v3_manifest.csv')
SHEETS = os.path.join(PROJ, 'other_laptop', 'data', 'crops_v3_sheets')
N_PAGES = 8
QUALITY = 92
MAX_W, MAX_H = 1200, 800        # the server's hard output cap
PAGE_DELAY = 0.5
MS_DELAY = 3.0
COOLDOWN = 180
MAX_COOLDOWNS = 8
Image.MAX_IMAGE_PIXELS = None

# Blank leaves cannot be separated from written ones by a fixed ink threshold:
# measured on real crops, a genuinely blank leaf scored 0.089 while a written
# astrology page scored 0.109, and no variant tried (Otsu fraction, absolute
# contrast, between-class variance) opened a usable gap.  So ink is reported
# as a RANKING and the blankest decile of each class is flagged for a human.
REVIEW_PCT = 10


# ------------------------------------------------------------------ fetching
class Fetcher:
    """One keep-alive connection to the image host."""

    def __init__(self, host):
        self.host = host
        self.conn = None
        self.cooldowns = 0

    def _connect(self):
        self.conn = http.client.HTTPSConnection(self.host, timeout=90)

    def get(self, path):
        for attempt in range(3):
            try:
                if self.conn is None:
                    self._connect()
                self.conn.request('GET', path, headers={'Connection': 'keep-alive'})
                r = self.conn.getresponse()
                body = r.read()
                if r.status == 200:
                    return Image.open(io.BytesIO(body))
                # 405 + an HTML "Human Verification" page is the rate limiter.
                # Wait it out; never try to defeat it.
                if r.status in (403, 405, 429, 503):
                    self._cooldown()
                else:
                    time.sleep(2 ** attempt)
            except Exception:
                try:
                    self.conn.close()
                except Exception:
                    pass
                self.conn = None
                time.sleep(2 ** attempt)
        raise RuntimeError('failed after 3 attempts: %s' % path)

    def _cooldown(self):
        self.cooldowns += 1
        if self.cooldowns > MAX_COOLDOWNS:
            sys.exit('\n!! Rate limited %d times. Stopping.\n'
                     '   Everything downloaded is kept - re-run later to resume.'
                     % MAX_COOLDOWNS)
        print('  ... rate limited; waiting %ds (%d/%d)'
              % (COOLDOWN, self.cooldowns, MAX_COOLDOWNS), flush=True)
        try:
            self.conn.close()
        except Exception:
            pass
        self.conn = None
        time.sleep(COOLDOWN)


def page_size(svc):
    with urllib.request.urlopen(svc + '/info.json', timeout=60) as f:
        d = json.loads(f.read())
    return int(d['width']), int(d['height'])


def scale_box(box, sx, sy, w, h):
    """Scale a box found on the preview back up to full-resolution coordinates."""
    L, T = max(0, int(box[0] * sx)), max(0, int(box[1] * sy))
    R, B = min(w, int(box[2] * sx)), min(h, int(box[3] * sy))
    if R - L < 64 or B - T < 64:
        raise ValueError('degenerate leaf box')
    return (L, T, R, B)


def fetch_leaf(f, svc, w, h):
    """Full-resolution crop of just the leaf, in about 4 requests."""
    path = urllib.parse.urlparse(svc).path
    prev = f.get('%s/full/full/0/default.jpg' % path)
    box, _ = palm_v2.find_leaf(prev)            # raises if no leaf (cover board)
    L, T, R, B = scale_box(box, w / prev.size[0], h / prev.size[1], w, h)
    out = Image.new('RGB', (R - L, B - T))
    # tile the BOX, not the page grid: a 3400x260 leaf needs 3 strips, not 6.
    y = T
    while y < B:
        rh = min(MAX_H, B - y)
        x = L
        while x < R:
            rw = min(MAX_W, R - x)
            im = f.get('%s/%d,%d,%d,%d/full/0/default.jpg' % (path, x, y, rw, rh))
            out.paste(im, (x - L, y - T))
            x += rw
        y += rh
    return out


def collect(items):
    """Download whatever is still missing, writing crops straight out."""
    f = Fetcher('images.eap.bl.uk')
    stats = collections.Counter()
    for cat, rows in items.items():
        print('\n##### %s : %d manuscripts #####' % (cat.upper(), len(rows)))
        for r in rows:
            folder = r['shelfmark'].replace('/', '')
            dst = os.path.join(CROPS, cat, folder)
            raw = os.path.join(bd.ROOT, cat, folder)
            os.makedirs(dst, exist_ok=True)
            have = len([x for x in os.listdir(dst) if x.endswith('.jpg')])
            if have >= N_PAGES:
                stats['skip'] += 1
                continue

            # the earlier dezoomify run left full pages for some manuscripts:
            # crop those locally instead of downloading them again.
            if os.path.isdir(raw):
                n = 0
                for fn in sorted(os.listdir(raw)):
                    if not fn.lower().endswith('.jpg'):
                        continue
                    dp = os.path.join(dst, fn)
                    if os.path.exists(dp):
                        n += 1
                        continue
                    try:
                        img = Image.open(os.path.join(raw, fn)).convert('RGB')
                        # Detect at 1200x800 and scale the box up, exactly as the
                        # download path does.  Detecting at full resolution here
                        # instead would shift the box by 2-6px, and because these
                        # pages are almost all Tantra that difference would track
                        # the class label - a confound, however small.
                        box = scale_box(palm_v2.find_leaf(
                            img.resize((MAX_W, MAX_H), Image.BILINEAR))[0],
                            img.size[0] / MAX_W, img.size[1] / MAX_H, *img.size)
                        img.crop(box).save(dp, quality=QUALITY)
                        n += 1
                    except Exception:
                        stats['cropfail'] += 1
                if n:
                    print('  %-14s %d crops from pages already on disk' % (folder, n))
                    stats['local'] += 1
                if n >= N_PAGES:
                    continue

            try:
                cv = bd.canvases(r['manifest_url'])
            except Exception as e:
                print('  SKIP %s (manifest: %s)' % (folder, e))
                stats['manifest'] += 1
                continue
            base = bd.safe(r['title'])
            got, t0 = 0, time.time()
            for i in bd.pick_pages(len(cv), N_PAGES):
                svc, lab = cv[i]
                dp = os.path.join(dst, '%s - %s.jpg' % (base, lab))
                if os.path.exists(dp):
                    got += 1
                    continue
                try:
                    w, h = page_size(svc)
                    fetch_leaf(f, svc, w, h).save(dp, quality=QUALITY)
                    got += 1
                except ValueError:
                    stats['noleaf'] += 1        # cover board / ruler shot
                except Exception:
                    stats['fetchfail'] += 1
                time.sleep(PAGE_DELAY)
            dt = time.time() - t0
            print('  %-14s %d/%d leaves  %5.1fs  %s'
                  % (folder, got, N_PAGES, dt, base[:30]))
            stats['downloaded'] += 1
            time.sleep(MS_DELAY)
    return stats


# ------------------------------------------------------------------ scoring
def ink_fraction(path):
    """Ink coverage after dividing out uneven lighting. A ranking, not a verdict."""
    im = Image.open(path).convert('L')
    im.thumbnail((640, 640), Image.BILINEAR)
    a = np.asarray(im, dtype=np.float32)
    bg = np.asarray(im.filter(ImageFilter.GaussianBlur(15)), dtype=np.float32)
    v = a / np.maximum(bg, 1.0)
    lo, hi = np.percentile(v, 1), np.percentile(v, 99)
    if hi <= lo:
        return 0.0
    v = np.clip((v - lo) / (hi - lo), 0, 1)
    h, _ = np.histogram(v, bins=256, range=(0, 1))
    if h.sum() == 0:
        return 0.0
    p = h / h.sum()
    om = np.cumsum(p)
    mu = np.cumsum(p * np.arange(256))
    with np.errstate(invalid='ignore', divide='ignore'):
        sb = (mu[-1] * om - mu) ** 2 / (om * (1 - om))
    t = int(np.nanargmax(sb)) / 255.0
    return float((v < t).mean())


def build_report(splits):
    out = []
    for cat in sorted(os.listdir(CROPS)):
        cdir = os.path.join(CROPS, cat)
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
                    frac = ink_fraction(p)
                except Exception:
                    continue
                out.append({'path': os.path.relpath(
                    p, os.path.dirname(CROPS)).replace(os.sep, '/'),
                    'cls': cat, 'source': src,
                    'split': splits.get(src, 'train'),
                    'ink': round(frac, 4), 'flag': ''})
    for cat in {r['cls'] for r in out}:
        rs = [r for r in out if r['cls'] == cat]
        cut = np.percentile([r['ink'] for r in rs], REVIEW_PCT) if rs else 0
        for r in rs:
            if r['ink'] <= cut:
                r['flag'] = 'REVIEW'
    with open(REPORT, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, ['path', 'cls', 'source', 'split', 'ink', 'flag'])
        w.writeheader()
        w.writerows(out)
    return out


def sheets(rows, per=40):
    """Contact sheets, blankest first. Leaves are ~8:1, so two wide columns."""
    os.makedirs(SHEETS, exist_ok=True)
    base = os.path.dirname(CROPS)
    by = collections.defaultdict(list)
    for r in rows:
        by[r['cls']].append(r)
    for cls, rs in sorted(by.items()):
        rs = sorted(rs, key=lambda x: float(x['ink']))
        pages = (len(rs) + per - 1) // per
        for page in range(pages):
            chunk = rs[page * per:(page + 1) * per]
            cols, tw = 2, 980
            th = int(tw / 5.5)
            sheet = Image.new('RGB', (cols * tw,
                                      ((len(chunk) + cols - 1) // cols) * th),
                              (245, 245, 245))
            for i, r in enumerate(chunk):
                try:
                    im = Image.open(os.path.join(base, r['path'])).convert('RGB')
                    im.thumbnail((tw - 6, th - 6), Image.BILINEAR)
                    sheet.paste(im, ((i % cols) * tw + 3, (i // cols) * th + 3))
                except Exception:
                    pass
            sheet.save(os.path.join(SHEETS, '%s_%02d.jpg' % (cls, page + 1)),
                       quality=85)
        print('  %-11s %d sheets' % (cls, pages))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--report-only', action='store_true')
    args = ap.parse_args()

    with open(CSV, encoding='utf-8') as fh:
        rows = list(csv.DictReader(fh))
    items = collections.OrderedDict()
    for r in rows:
        items.setdefault(r['class'], []).append(r)
    if args.limit:
        items = collections.OrderedDict((c, v[:args.limit]) for c, v in items.items())
    splits = {r['shelfmark'].replace('/', ''): r['split'] for r in rows}

    os.makedirs(CROPS, exist_ok=True)
    if not args.report_only:
        total = sum(len(v) for v in items.values())
        print('manuscripts: %d   pages each: %d' % (total, N_PAGES))
        print('crops -> %s' % CROPS)
        st = collect(items)
        print('\ndownloaded %d, cropped-locally %d, already done %d'
              % (st['downloaded'], st['local'], st['skip']))
        print('no leaf found %d, fetch failures %d, manifest failures %d'
              % (st['noleaf'], st['fetchfail'], st['manifest']))

    print('\n##### REPORT #####')
    out = build_report(splits)
    sheets(out)

    per = collections.Counter(r['cls'] for r in out)
    src = collections.Counter()
    for r in out:
        src[(r['cls'], r['source'])] += 1
    ms = collections.Counter(c for c, _ in src)
    print('\n===== SUMMARY =====')
    for c in sorted(per):
        print('%-11s %5d crops   %3d manuscripts' % (c, per[c], ms[c]))
    print('flagged for review : %d  (blankest %d%% of each class)'
          % (len([r for r in out if r['flag']]), REVIEW_PCT))
    print('\nreport : %s' % REPORT)
    print('sheets : %s' % SHEETS)


if __name__ == '__main__':
    main()
