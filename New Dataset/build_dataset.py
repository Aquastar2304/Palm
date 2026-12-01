# -*- coding: utf-8 -*-
"""Build a 3-class palm-leaf training set (~2 GB per class) from the EAP manifests."""
import openpyxl, collections, io, sys, os, json, csv, subprocess, random, urllib.request, time

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', line_buffering=True)

_HERE = os.path.dirname(os.path.abspath(__file__))

# Override any of these with environment variables to run elsewhere.
XLSX = os.environ.get('PALM_XLSX', os.path.join(_HERE, 'EAP_palm_leaf_Tamil_IIIF_manifests.xlsx'))
ROOT = os.environ.get('PALM_OUT', _HERE)
DEZ = os.environ.get('DEZOOMIFY', r'C:/Users/sohan/Downloads/dezoomify-rs.exe')

BUDGET = float(os.environ.get('PALM_GB', '2.0')) * 1024 ** 3   # hard cap per category
N_MANIFESTS = int(os.environ.get('PALM_MANIFESTS', '40'))      # manuscripts per category
N_PAGES = int(os.environ.get('PALM_PAGES', '22'))              # pages sampled per manuscript
MAX_PER_TITLE = 2             # stop one title dominating a class

ASTRO = ['சோதிட', 'ஜோதிட', 'ஜாதக', 'சாதக', 'ஆரூட', 'பஞ்சாங்க', 'இராசி', 'நட்சத்திர',
         'கோளறு', 'நிமித்த', 'astrolog', 'horoscope', 'almanac', 'zodiac', 'panchang']
AYUR = ['மருத்துவ', 'மருந்து', 'வைத்திய', 'வாகட', 'நோய்', 'ஆயுர்வேத', 'சித்த மருத்துவ', 'தைல',
        'சூரண', 'லேகிய', 'பற்பம்', 'பஸ்பம', 'கஷாய', 'சரக்கு', 'medicine', 'medical', 'ayurved',
        'siddha', 'remedy', 'treatment', 'therapeut', 'வைத்ய', 'யூநாநி', 'unani',
        'குண விளக்க', 'பதார்த்த குண']
LIT = ['பாடல்', 'பாட்டு', 'கவி', 'புராண', 'காப்பிய', 'கதை', 'சதக', 'மாலை', 'அந்தாதி',
       'பிள்ளைத்தமிழ்', 'கோவை', 'உலா', 'பள்ளு', 'குறவஞ்சி', 'நாடக', 'வெண்பா', 'அகவல',
       'கீர்த்தன', 'தேவாரம்', 'திருவாசக', 'திருப்புகழ்', 'திருவாய்மொழி', 'நீதி', 'இலக்கிய',
       'மூதுரை', 'ஆத்திசூடி', 'கும்மி', 'தாலாட்டு', 'சிந்து', 'விருத்தம்', 'பதிகம்',
       'ஸ்தோத்திர', 'துதி', 'literature', 'poem', 'song', 'hymn', 'story', 'poetry',
       'verse', 'ballad', 'epic', 'purana', 'இராமாயண', 'ராமாயண', 'மகாபாரத', 'பாரத',
       'பாகவத', 'குறள்', 'காண்டம்', 'அம்மானை', 'வசனம்', 'திருமொழி', 'லீலை', 'நவநீத',
       'மனனம்', 'சரித்திர', 'கலம்பக', 'பரணி', 'தூது', 'பிரபந்த', 'கீர்த்தனை', 'நொண்டி']

CATS = {'astrology': ASTRO, 'ayurveda': AYUR, 'literature': LIT}

BAD = set('<>:"/|?*\n\r\t') | {chr(92)}


def cats_of(title):
    low = title.lower()
    return [c for c, kws in CATS.items() if any(k in low for k in kws)]


def safe(name, limit=48):
    out = ''.join(' ' if ch in BAD else ch for ch in name)
    out = ' '.join(out.split()).strip(' .')
    return out[:limit].strip(' .') or 'untitled'


def select():
    """Round-robin over distinct titles so each class spans many different works."""
    wb = openpyxl.load_workbook(XLSX, read_only=True)
    ws = wb['IIIF Manifests']
    pool = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in ws.iter_rows(min_row=2, values_only=True):
        if not r[4]:
            continue
        shelf, title = r[1], (r[2] or '').strip()
        n = r[3] if isinstance(r[3], int) else 0
        hits = cats_of(title)
        if len(hits) != 1 or n < 25:   # drop ambiguous labels and short manuscripts
            continue
        pool[hits[0]][title].append((shelf, title, n, r[4]))

    chosen = {}
    for cat in CATS:
        rnd = random.Random(20261021)
        titles = sorted(pool[cat])
        rnd.shuffle(titles)
        for t in titles:
            pool[cat][t].sort(key=lambda x: -x[2])
        picked, depth = [], 0
        while len(picked) < N_MANIFESTS and depth < MAX_PER_TITLE:
            for t in titles:
                if len(picked) >= N_MANIFESTS:
                    break
                if len(pool[cat][t]) > depth:
                    picked.append(pool[cat][t][depth])
            depth += 1
        chosen[cat] = picked
    return chosen


def canvases(manifest_url, tries=4):
    """Fetch a manifest, retrying through transient network/DNS failures."""
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(manifest_url, timeout=60) as f:
                m = json.loads(f.read().decode('utf-8'))
            break
        except Exception:
            if attempt == tries - 1:
                raise
            time.sleep(2 ** (attempt + 1))
    out = []
    for c in m['items']:
        body = c['items'][0]['items'][0]['body']
        svc = body.get('service', [{}])[0].get('id') or body['id'].split('/full/')[0]
        lab = list(c.get('label', {}).values())
        out.append((svc, lab[0][0] if lab else str(len(out) + 1)))
    return out


def pick_pages(total, want):
    """Evenly spaced pages, skipping the first two (covers / blank leaves)."""
    start = 2 if total > want + 2 else 0
    span = total - start
    if span <= want:
        return list(range(start, total))
    return [start + (i * span) // want for i in range(want)]


def valid_jpeg(path):
    try:
        if os.path.getsize(path) < 1000:
            return False
        with open(path, 'rb') as fh:
            fh.seek(-2, 2)
            return fh.read() == b'\xff\xd9'
    except OSError:
        return False


def main():
    sel = select()
    report = []
    for cat in ['astrology', 'ayurveda', 'literature']:
        items = sel[cat]
        cdir = os.path.join(ROOT, cat)
        os.makedirs(cdir, exist_ok=True)
        used = 0
        meta = open(os.path.join(cdir, '_manifests.csv'), 'w', newline='', encoding='utf-8')
        mw = csv.writer(meta)
        mw.writerow(['folder', 'shelfmark', 'title', 'manifest_url', 'total_pages', 'pages_taken'])
        print('\n##### %s : %d manuscripts #####' % (cat.upper(), len(items)))
        consec_fail = 0
        for shelf, title, n, url in items:
            if used >= BUDGET:
                print('  [budget reached]')
                break
            folder = shelf.replace('/', '')
            fdir = os.path.join(cdir, folder)
            os.makedirs(fdir, exist_ok=True)
            try:
                cv = canvases(url)
                consec_fail = 0
            except Exception as e:
                consec_fail += 1
                print('  SKIP %s (manifest unreachable after retries: %s)' % (folder, e))
                if consec_fail >= 3:
                    meta.close()
                    print('\n!! %d manifests failed in a row - the network or DNS is down.' % consec_fail)
                    print('   Stopping here rather than burning through the remaining list.')
                    print('   Fix the connection and run this script again: everything already')
                    print('   downloaded is kept, and the manuscripts it skipped are retried.')
                    sys.exit(1)
                continue
            idxs = pick_pages(len(cv), N_PAGES)
            base = safe(title)
            got = 0
            for i in idxs:
                if used >= BUDGET:
                    break
                svc, lab = cv[i]
                out = os.path.join(fdir, '%s - %s.jpg' % (base, lab))
                if valid_jpeg(out):
                    used += os.path.getsize(out)
                    got += 1
                    continue
                for attempt in range(3):
                    # dezoomify writes non-cp1252 bytes on stderr; decoding them in the
                    # reader thread raises, so discard its output instead of capturing.
                    subprocess.run([DEZ, '-w', '4288', svc + '/info.json', out],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    if valid_jpeg(out):
                        break
                    if os.path.exists(out):
                        os.remove(out)      # partial/corrupt: force a clean retry
                    time.sleep(2 ** attempt)
                if valid_jpeg(out):
                    used += os.path.getsize(out)
                    got += 1
                time.sleep(0.05)
            mw.writerow([folder, shelf, title, url, len(cv), got])
            meta.flush()
            print('  %-12s %3d/%-3d pages  %-36s [%.2f GB]'
                  % (folder, got, len(idxs), base[:36], used / 1024 ** 3))
        meta.close()
        report.append((cat, len(items), used))

    print('\n===== SUMMARY =====')
    for cat, n, used in report:
        print('%-11s %2d manuscripts  %.2f GB' % (cat, n, used / 1024 ** 3))


if __name__ == '__main__':
    main()
