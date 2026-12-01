# -*- coding: utf-8 -*-
"""Add a 4th class (tantra / mantra manuscripts) to the palm-leaf training set.

Kept separate from build_dataset.py on purpose: folding these keywords into that
file's CATS would change cats_of() for the existing three classes and reshuffle
manuscripts already downloaded.
"""
import collections, csv, io, os, random, subprocess, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_dataset as bd

# build_dataset already wrapped sys.stdout on import; wrapping it a second time
# closes the underlying buffer when the intermediate wrapper is collected.
sys.stdout.reconfigure(encoding='utf-8', line_buffering=True)

import openpyxl

CLASS = 'tantra'
N_MANIFESTS = int(os.environ.get('TANTRA_MANIFESTS', '40'))
N_PAGES = int(os.environ.get('TANTRA_PAGES', '20'))      # 40 x 20 = 800 images
BUDGET = float(os.environ.get('TANTRA_GB', '1.8')) * 1024 ** 3
# Only 33 distinct tantra titles exist, so allow a 3rd manuscript per title to
# reach 40. Repeats are different physical manuscripts, not duplicate content.
MAX_PER_TITLE = int(os.environ.get('TANTRA_PER_TITLE', '3'))
MIN_PAGES = 25

# Occult subject matter: mantra, yantra, maaranam, vasiyam, sorcery.
KW = ['தந்திர', 'தாந்த்ரீக', 'மந்திர', 'மாந்திரீக', 'யந்திர', 'வசிய', 'சூனிய', 'பில்லி',
      'அபிசார', 'ஏவல்', 'மோகன', 'ஸ்தம்பன', 'உச்சாடன', 'மாரண',
      'tantra', 'mantra', 'magic', 'sorcery', 'yantra']

# Keyword look-alikes that are really something else:
#   மந்திரி = minister, பஞ்சதந்திர = Panchatantra fables,
#   திருமந்திர = Thirumandiram (Shaiva poem), மேருமந்திர புராணம் = Jain purana.
NOT_TANTRA = ['புராண', 'கதை', 'பஞ்சதந்திர', 'திருமந்திர', 'மந்திரி', 'வசனம்',
              'மாலை', 'சதக', 'காண்டம்']

# Bundles mixing mantras with medical recipes - genuinely ambiguous, so excluded.
MEDICAL = ['மருத்துவ', 'மருந்து', 'வைத்திய', 'வாகட', 'நோய்', 'சூத்திரம்',
           'சூரண', 'லேகிய', 'பற்பம்']


def is_tantra(title):
    if not any(k in title.lower() for k in KW):
        return False
    if any(k in title for k in NOT_TANTRA) or any(k in title for k in MEDICAL):
        return False
    return not bd.cats_of(title)   # must not also look like one of the other 3 classes


def select():
    wb = openpyxl.load_workbook(bd.XLSX, read_only=True)
    ws = wb['IIIF Manifests']
    pool = collections.defaultdict(list)
    for r in ws.iter_rows(min_row=2, values_only=True):
        if not r[4]:
            continue
        shelf, title = r[1], (r[2] or '').strip()
        n = r[3] if isinstance(r[3], int) else 0
        if n >= MIN_PAGES and is_tantra(title):
            pool[title].append((shelf, title, n, r[4]))

    rnd = random.Random(20261021)
    titles = sorted(pool)
    rnd.shuffle(titles)
    for t in titles:
        pool[t].sort(key=lambda x: -x[2])
    picked, depth = [], 0
    while len(picked) < N_MANIFESTS and depth < MAX_PER_TITLE:
        for t in titles:
            if len(picked) >= N_MANIFESTS:
                break
            if len(pool[t]) > depth:
                picked.append(pool[t][depth])
        depth += 1
    return picked


def main():
    items = select()
    cdir = os.path.join(bd.ROOT, CLASS)
    os.makedirs(cdir, exist_ok=True)
    used = 0
    meta = open(os.path.join(cdir, '_manifests.csv'), 'w', newline='', encoding='utf-8')
    mw = csv.writer(meta)
    mw.writerow(['folder', 'shelfmark', 'title', 'manifest_url', 'total_pages', 'pages_taken'])
    print('##### %s : %d manuscripts x %d pages #####' % (CLASS.upper(), len(items), N_PAGES))

    consec_fail = 0
    for shelf, title, n, url in items:
        if used >= BUDGET:
            print('  [budget reached]')
            break
        folder = shelf.replace('/', '')
        fdir = os.path.join(cdir, folder)
        os.makedirs(fdir, exist_ok=True)
        try:
            cv = bd.canvases(url)
            consec_fail = 0
        except Exception as e:
            consec_fail += 1
            print('  SKIP %s (manifest unreachable after retries: %s)' % (folder, e))
            if consec_fail >= 3:
                meta.close()
                print('\n!! %d manifests failed in a row - the network or DNS is down.' % consec_fail)
                print('   Stopping here. Fix the connection and re-run; nothing is lost.')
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
        print('  %-12s %3d/%-3d pages  %-36s [%.2f GB]'
              % (folder, got, len(idxs), base[:36], used / 1024 ** 3))
    meta.close()
    print('\n===== %s: %d manuscripts, %.2f GB =====' % (CLASS, len(items), used / 1024 ** 3))


if __name__ == '__main__':
    main()
