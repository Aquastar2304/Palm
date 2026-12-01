# -*- coding: utf-8 -*-
"""Download the manuscripts listed in download_next.csv.

Same machinery as build_dataset.py - same IIIF manifests, same 22 evenly
spaced pages, same dezoomify width, same retry and resume behaviour.  The only
difference is that the list of manuscripts comes from the CSV instead of being
re-selected, so the manuscripts already on disk are left alone.

Safe to stop and re-run: a page that is already a complete JPEG is skipped, so
an interrupted run picks up where it left off.  _manifests.csv is APPENDED to,
never rewritten, so the record of the original 40 per class survives.
"""
import os, sys, csv, io, time, collections
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', line_buffering=True)

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import build_dataset as bd

CSV = os.environ.get('PALM_LIST', os.path.join(_HERE, 'download_next.csv'))
N_PAGES = int(os.environ.get('PALM_PAGES', '22'))
BUDGET = float(os.environ.get('PALM_GB', '4.0')) * 1024 ** 3   # per class
ONLY = os.environ.get('PALM_ONLY', '')     # e.g. PALM_ONLY=Tantra to do one class


def main():
    if not os.path.exists(bd.DEZ):
        sys.exit('dezoomify-rs not found at %s - set DEZOOMIFY' % bd.DEZ)
    with open(CSV, encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    by = collections.OrderedDict()
    for r in rows:
        if ONLY and r['class'] != ONLY:
            continue
        by.setdefault(r['class'], []).append(r)
    if not by:
        sys.exit('nothing to do - %s is empty or PALM_ONLY matched nothing' % CSV)

    print('list: %s' % CSV)
    print('plan: %s' % '  '.join('%s %d' % (c, len(v)) for c, v in by.items()))
    print('pages per manuscript: %d     budget: %.1f GB per class' % (N_PAGES, BUDGET / 1024 ** 3))

    report = []
    for cat, items in by.items():
        cdir = os.path.join(bd.ROOT, cat)
        os.makedirs(cdir, exist_ok=True)
        mpath = os.path.join(cdir, '_manifests.csv')
        new_file = not os.path.exists(mpath)
        meta = open(mpath, 'a', newline='', encoding='utf-8')
        mw = csv.writer(meta)
        if new_file:
            mw.writerow(['folder', 'shelfmark', 'title', 'manifest_url',
                         'total_pages', 'pages_taken'])
        used = 0
        print('\n##### %s : %d new manuscripts #####' % (cat.upper(), len(items)))
        consec_fail = 0
        for r in items:
            if used >= BUDGET:
                print('  [budget reached for %s]' % cat)
                break
            shelf, title, url = r['shelfmark'], r['title'], r['manifest_url']
            folder = shelf.replace('/', '')
            fdir = os.path.join(cdir, folder)
            os.makedirs(fdir, exist_ok=True)
            try:
                cv = bd.canvases(url)
                consec_fail = 0
            except Exception as e:
                consec_fail += 1
                print('  SKIP %s (manifest unreachable: %s)' % (folder, e))
                if consec_fail >= 3:
                    meta.close()
                    print('\n!! 3 manifests failed in a row - network or DNS is down.')
                    print('   Everything downloaded so far is kept.  Fix the connection')
                    print('   and run this script again; it resumes where it stopped.')
                    sys.exit(1)
                continue
            idxs = bd.pick_pages(len(cv), N_PAGES)
            base = bd.safe(title)
            got = 0
            for i in idxs:
                if used >= BUDGET:
                    break
                svc, lab = cv[i]
                out = os.path.join(fdir, '%s - %s.jpg' % (base, lab))
                if bd.valid_jpeg(out):
                    used += os.path.getsize(out)
                    got += 1
                    continue
                for attempt in range(3):
                    # dezoomify writes non-cp1252 bytes on stderr; discard its output.
                    import subprocess
                    subprocess.run([bd.DEZ, '-w', '4288', svc + '/info.json', out],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    if bd.valid_jpeg(out):
                        break
                    if os.path.exists(out):
                        os.remove(out)
                    time.sleep(2 ** attempt)
                if bd.valid_jpeg(out):
                    used += os.path.getsize(out)
                    got += 1
                time.sleep(0.05)
            mw.writerow([folder, shelf, title, url, len(cv), got])
            meta.flush()
            print('  %-12s %3d/%-3d pages  %-34s [%.2f GB]'
                  % (folder, got, len(idxs), base[:34], used / 1024 ** 3))
        meta.close()
        report.append((cat, len(items), used))

    print('\n===== SUMMARY =====')
    for cat, n, used in report:
        print('%-11s %3d manuscripts  %.2f GB' % (cat, n, used / 1024 ** 3))
    print('\nNext: re-crop and rebuild the manifest before training.')


if __name__ == '__main__':
    main()
