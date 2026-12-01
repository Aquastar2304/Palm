"""
STAGE 1 - full 4096-d tiles.

    python stage1_full_tiles.py

Only linear and online learners go here: they are the ones that handle 4096
dimensions without blowing up.  Trees, kernel SVM and KNN wait for Stage 2
(PCA-256).

Results are appended to results_stage1_full_tiles.csv after EVERY model, so
Ctrl-C at any point keeps whatever already finished.  Models run fastest-first.

Evaluation happens at three levels:
    tile    - one row of X
    crop    - majority vote over the tiles of one cropped leaf
    source  - majority vote over the crops of one manuscript   <- headline

CV is StratifiedGroupKFold grouped by SOURCE.  Never use plain K-Fold here:
tiles from one manuscript would land in both train and test and the score
stops meaning anything.
"""
import csv, json, time, os
import numpy as np
from collections import Counter

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (accuracy_score, f1_score, confusion_matrix,
                             classification_report)
from sklearn.linear_model import (RidgeClassifier, SGDClassifier,
                                  LogisticRegression, Perceptron)
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import NearestCentroid

# ========================= CONFIG =========================
OUT   = r"C:\Users\sohan\OneDrive\Documents\Projects\Project Palm\alexnet\features_v2"
FOLDS = 5
SUBSAMPLE = None     # set e.g. 20000 to rehearse quickly; None = all 58k tiles
RESULTS = os.path.join(OUT, "results_stage1_full_tiles.csv")
CONFUSE = os.path.join(OUT, "confusion_stage1.txt")

# fastest first - Ctrl-C after any of them and the earlier rows are kept
MODELS = [
    ("NearestCentroid",    lambda: NearestCentroid()),
    ("GaussianNB",         lambda: GaussianNB()),
    ("Perceptron",         lambda: Perceptron(class_weight="balanced",
                                              max_iter=50, random_state=0)),
    ("RidgeClassifier",    lambda: RidgeClassifier(alpha=1.0,
                                                   class_weight="balanced")),
    ("SGD_log",            lambda: SGDClassifier(loss="log_loss", max_iter=30,
                                                 class_weight="balanced",
                                                 random_state=0, n_jobs=3)),
    ("SGD_hinge",          lambda: SGDClassifier(loss="hinge", max_iter=30,
                                                 class_weight="balanced",
                                                 random_state=0, n_jobs=3)),
    # LinearSVC upcasts to float64 internally -> ~1.5 GB extra. Close Chrome.
    ("LinearSVC",          lambda: LinearSVC(C=1.0, class_weight="balanced",
                                             dual=False, max_iter=3000)),
    # by far the slowest at 4096-d; last on purpose
    ("LogisticRegression", lambda: LogisticRegression(max_iter=200, n_jobs=3,
                                                      class_weight="balanced")),
]

# ========================= LOAD =========================
print("loading features ...", flush=True)
Xmm = np.load(os.path.join(OUT, "X.npy"), mmap_mode="r")
y   = np.load(os.path.join(OUT, "y.npy")).astype(np.int64)
g   = np.load(os.path.join(OUT, "groups.npy")).astype(np.int64)
classes = json.load(open(os.path.join(OUT, "classes.json")))
sources = json.load(open(os.path.join(OUT, "sources.json")))

# tile -> crop id, from the tiles manifest (its "row" column indexes X)
rows = list(csv.DictReader(open(os.path.join(OUT, "tiles_manifest.csv"),
                               encoding="utf-8")))
assert len(rows) == len(y), f"manifest {len(rows)} != X {len(y)}"
crop_of, seen = np.zeros(len(y), np.int32), {}
for i, r in enumerate(rows):
    crop_of[i] = seen.setdefault(r["path"], len(seen))
print(f"tiles {Xmm.shape}  crops {len(seen)}  sources {len(sources)}  "
      f"classes {classes}")

idx = np.arange(len(y))
if SUBSAMPLE:
    idx = np.sort(np.random.default_rng(0).choice(len(y), SUBSAMPLE, False))
    print(f"SUBSAMPLE -> {len(idx):,} tiles")

# L2-normalise in chunks so exactly one float32 copy is held (~950 MB)
n = len(idx)
X = np.empty((n, 4096), np.float32)
for i in range(0, n, 4096):
    b = np.asarray(Xmm[idx[i:i + 4096]], dtype=np.float32)
    b /= (np.linalg.norm(b, axis=1, keepdims=True) + 1e-6)
    X[i:i + 4096] = b
y, g, crop_of = y[idx], g[idx], crop_of[idx]
print(f"X in RAM: {X.nbytes / 1e6:.0f} MB\n")


# ========================= HELPERS =========================
def vote(pred, key):
    """Majority-vote predictions up to the unit given by `key`."""
    return {k: Counter(pred[key == k].tolist()).most_common(1)[0][0]
            for k in np.unique(key)}


def truth(yv, key):
    return {k: int(yv[key == k][0]) for k in np.unique(key)}


def write_row(r):
    new = not os.path.exists(RESULTS)
    with open(RESULTS, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["model", "level", "accuracy", "macro_f1",
                        "train_acc", "gap", "seconds"])
        w.writerow(r)


# ========================= RUN =========================
cv = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=0)
splits = list(cv.split(X, y, g))
print(f"{FOLDS}-fold StratifiedGroupKFold, grouped by source\n")

for name, make in MODELS:
    t0 = time.time()
    print(f"=== {name} ===", flush=True)
    tl_p, tl_t, cr_p, cr_t, sr_p, sr_t, tr_acc = [], [], [], [], [], [], []
    try:
        for fi, (tr, te) in enumerate(splits):
            clf = make().fit(X[tr], y[tr])
            p = clf.predict(X[te])
            tl_p.append(p)
            tl_t.append(y[te])
            tr_acc.append(accuracy_score(y[tr], clf.predict(X[tr])))

            c_of, g_te, y_te = crop_of[te], g[te], y[te]
            cvote, ctrue = vote(p, c_of), truth(y_te, c_of)
            cr_p += [cvote[k] for k in cvote]
            cr_t += [ctrue[k] for k in cvote]

            # the source vote is taken over that source's CROP votes
            bysrc = {}
            for k in cvote:
                bysrc.setdefault(int(g_te[c_of == k][0]), []).append(cvote[k])
            svote = {s: Counter(v).most_common(1)[0][0]
                     for s, v in bysrc.items()}
            strue = truth(y_te, g_te)
            sr_p += [svote[s] for s in svote]
            sr_t += [strue[s] for s in svote]
            print(f"   fold {fi + 1}/{FOLDS} done ({time.time() - t0:.0f}s)",
                  flush=True)
    except MemoryError:
        print(f"   !! MemoryError - skipping {name}. "
              f"Close apps, or wait for Stage 2 (PCA).\n")
        continue

    secs = time.time() - t0
    tl_p, tl_t = np.concatenate(tl_p), np.concatenate(tl_t)
    ta = float(np.mean(tr_acc))
    tile_acc = accuracy_score(tl_t, tl_p)
    for level, pp, tt in [("tile", tl_p, tl_t),
                          ("crop", np.array(cr_p), np.array(cr_t)),
                          ("source", np.array(sr_p), np.array(sr_t))]:
        a = accuracy_score(tt, pp)
        f = f1_score(tt, pp, average="macro")
        write_row([name, level, f"{a:.4f}", f"{f:.4f}",
                   f"{ta:.4f}" if level == "tile" else "",
                   f"{ta - tile_acc:.4f}" if level == "tile" else "",
                   f"{secs:.1f}"])
        print(f"   {level:<7} acc {a:.4f}   macroF1 {f:.4f}")
    print(f"   train acc {ta:.4f}   overfit gap {ta - tile_acc:.4f}")
    print(f"   {secs:.0f}s\n", flush=True)

    with open(CONFUSE, "a", encoding="utf-8") as f:
        f.write(f"\n===== {name}  (SOURCE level, n={len(sr_t)}) =====\n")
        f.write("rows = true, cols = predicted; order " + str(classes) + "\n")
        f.write(str(confusion_matrix(sr_t, sr_p)) + "\n")
        f.write(classification_report(sr_t, sr_p, target_names=classes,
                                      zero_division=0))

print("done.")
print("results  :", RESULTS)
print("confusion:", CONFUSE)
print("\nchance baseline = 0.250 (4 classes).  Largest-class baseline at tile "
      f"level = {max(Counter(y.tolist()).values()) / len(y):.3f}")
