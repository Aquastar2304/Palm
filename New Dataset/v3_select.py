# -*- coding: utf-8 -*-
"""v3 selection: 3 classes, as many MANUSCRIPTS as the corpus allows, 8 pages each.

Changes from the original build:
  * MIN_PAGES 25 -> 10.  Only 8 pages are taken per manuscript, so a 12-page
    manuscript is just as usable as a 300-page one, and the old filter was
    discarding a third of Tantra for nothing.
  * The archive mix is equalised ACROSS classes, so knowing a manuscript's EAP
    archive tells you as little as possible about its class.
  * Small archives are marked as a held-out test split, to measure transfer to
    a different photography campaign rather than only within-pool CV.

Manuscripts already on disk are kept and never re-downloaded; they are counted
as fixed when the archive mix is balanced.
"""
import sys, os, re, csv, collections
sys.stdout.reconfigure(encoding='utf-8')
HERE = os.path.dirname(os.path.abspath(__file__))
CROPS = r'C:\Users\sohan\OneDrive\Documents\Projects\Project Palm\other_laptop\data\crops'
sys.path.insert(0, HERE)
import openpyxl, build_dataset as bd, build_tantra as bt

CLS = ['astrology', 'literature', 'Tantra']
MIN_PAGES = 10
HELDOUT = {'EAP810', 'EAP689', 'EAP1056', 'EAP1063', 'EAP1294', 'EAP458'}
strip = lambda s: re.sub(r'[^A-Za-z0-9]', '', s or '')
arch = lambda s: (s or '').split('/')[0]


def load():
    wb = openpyxl.load_workbook(bd.XLSX, read_only=True)
    ws = wb['IIIF Manifests']
    out = []
    for r in ws.iter_rows(min_row=2, values_only=True):
        if not r[4]:
            continue
        shelf, title = r[1] or '', (r[2] or '').strip()
        n = r[3] if isinstance(r[3], int) else 0
        if n < MIN_PAGES:
            continue
        if bt.is_tantra(title):
            c = 'Tantra'
        else:
            h = bd.cats_of(title)
            c = h[0] if len(h) == 1 else None
        if c in CLS:
            out.append((c, shelf, title, n, r[4]))
    return out


def main():
    rows = load()
    used = {f: c for c in os.listdir(CROPS) for f in os.listdir(os.path.join(CROPS, c))}
    avail = collections.Counter(c for c, *_ in rows)
    have = collections.Counter(v for v in used.values() if v in CLS)
    TARGET = min(avail[c] for c in CLS)
    print('pool at >={} pages: {}'.format(MIN_PAGES, dict(avail)))
    print('already on disk   : {}'.format(dict(have)))
    print('TARGET per class  : {}  (capped by the smallest class)'.format(TARGET))
    print()

    cur = {c: collections.Counter() for c in CLS}
    pool = {c: collections.defaultdict(list) for c in CLS}
    for c, shelf, title, n, url in rows:
        if strip(shelf) in used:
            cur[c][arch(shelf)] += 1
        else:
            pool[c][arch(shelf)].append((shelf, title, n, url))
    for c in CLS:
        for a in pool[c]:
            pool[c][a].sort(key=lambda x: -x[2])

    def obj(st):
        arcs = {a for c in CLS for a in st[c]}
        tot = {c: sum(st[c].values()) or 1 for c in CLS}
        bar = {a: sum(st[c][a] / tot[c] for c in CLS) / len(CLS) for a in arcs}
        return sum(abs(st[c][a] / tot[c] - bar[a]) for c in CLS for a in arcs)

    live = {c: collections.Counter(cur[c]) for c in CLS}
    take = {c: collections.Counter() for c in CLS}
    need = {c: TARGET - sum(cur[c].values()) for c in CLS}
    while any(need[c] > 0 for c in CLS):
        best = None
        for c in CLS:
            if need[c] <= 0:
                continue
            for a in pool[c]:
                if take[c][a] >= len(pool[c][a]):
                    continue
                live[c][a] += 1
                v = obj(live)
                live[c][a] -= 1
                if best is None or v < best[0]:
                    best = (v, c, a)
        if best is None:
            break
        _, c, a = best
        live[c][a] += 1
        take[c][a] += 1
        need[c] -= 1

    def prior(st):
        arcs = {a for c in CLS for a in st[c]}
        tot = sum(sum(st[c].values()) for c in CLS)
        return sum(max(st[c][a] for c in CLS) for a in arcs) / tot

    print('{:<11} {:>5} {:>6}   archive mix after collection'.format('class', 'now', 'after'))
    print('-' * 74)
    for c in CLS:
        t = sum(live[c].values())
        mix = '  '.join('{} {:.0f}%'.format(a, 100 * k / t) for a, k in live[c].most_common(5))
        print('{:<11} {:>5} {:>6}   {}'.format(c, sum(cur[c].values()), t, mix))
    print()
    print('archive-only accuracy  before {:.3f}  ->  after {:.3f}   (chance {:.3f})'.format(
        prior(cur), prior(live), 1 / len(CLS)))

    out = []
    for c in CLS:
        for a, k in take[c].items():
            for shelf, title, n, url in pool[c][a][:k]:
                out.append((c, shelf, title, n, 'test' if a in HELDOUT else 'train', url))
    out.sort(key=lambda x: (x[0], x[1]))
    dest = os.path.join(HERE, 'collect_v3.csv')
    with open(dest, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['class', 'shelfmark', 'title', 'pages', 'split', 'manifest_url'])
        w.writerows(out)

    print()
    print('NEW manuscripts to download: {}'.format(len(out)))
    for c in CLS:
        s = [x for x in out if x[0] == c]
        print('  {:<11} {:>4} new   ({} already on disk)'.format(c, len(s), sum(cur[c].values())))
    print('new images at 8 pages each: {}'.format(len(out) * 8))
    print()
    ho = {c: sum(1 for a, k in live[c].items() if a in HELDOUT for _ in range(k)) for c in CLS}
    print('held-out archives {} would give: {}'.format(sorted(HELDOUT), ho))
    print()
    print('written: {}'.format(dest))


if __name__ == '__main__':
    main()
