"""Does PCA-256 / crop-pooling cost accuracy?  Measured on the real features.

Compares, under identical source-grouped CV:
    full 4096-d tiles  vs  PCA-256 tiles  vs  crop-pooled  vs  crop-pooled PCA-256

RidgeClassifier is the probe: it solves via a 4096x4096 Gram matrix, so it is
fast and low-memory even at full dimensionality, which keeps the comparison
honest (same classifier everywhere, only the features change).
PCA is fitted inside each training fold - never on the test fold.
"""
import csv, json, time
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score, f1_score

OUT = r"C:\Users\sohan\OneDrive\Documents\Projects\Project Palm\alexnet\features_v2"
SUB = 20000          # tiles subsampled for the full-dim arm (keeps RAM < 400 MB)
NDIM = 256
FOLDS = 3
rng = np.random.default_rng(0)

X = np.load(OUT + r"\X.npy", mmap_mode="r")
y = np.load(OUT + r"\y.npy")
g = np.load(OUT + r"\groups.npy")
classes = json.load(open(OUT + r"\classes.json"))
print(f"tiles {X.shape}  classes {classes}  sources {len(np.unique(g))}")


def l2(a):
    return a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-6)


def evaluate(Xm, ym, gm, ndim, tag):
    t0 = time.time()
    accs, f1s = [], []
    cv = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=0)
    for tr, te in cv.split(Xm, ym, gm):
        Xtr, Xte = Xm[tr], Xm[te]
        if ndim:
            p = PCA(n_components=ndim, svd_solver="randomized", random_state=0)
            Xtr = p.fit_transform(Xtr)          # fit on TRAIN fold only
            Xte = p.transform(Xte)
            Xtr, Xte = l2(Xtr), l2(Xte)
        clf = RidgeClassifier(alpha=1.0, class_weight="balanced").fit(Xtr, ym[tr])
        pr = clf.predict(Xte)
        accs.append(accuracy_score(ym[te], pr))
        f1s.append(f1_score(ym[te], pr, average="macro"))
    print(f"  {tag:34} acc {np.mean(accs):.4f} +/- {np.std(accs):.4f}   "
          f"macroF1 {np.mean(f1s):.4f}   [{time.time() - t0:.0f}s]")
    return float(np.mean(accs)), float(np.mean(f1s))


# ---------------- tile level ----------------
idx = np.sort(rng.choice(len(y), size=min(SUB, len(y)), replace=False))
Xs = l2(np.asarray(X[idx], dtype=np.float32))
ys, gs = y[idx], g[idx]
print(f"\nTILE LEVEL  (subsample {len(idx):,} tiles, {len(np.unique(gs))} sources)")
a1, f1_ = evaluate(Xs, ys, gs, None, "full 4096-d")
a2, f2_ = evaluate(Xs, ys, gs, NDIM, f"PCA-{NDIM}")
print(f"  -> PCA cost: {100 * (a1 - a2):+.2f} acc points, "
      f"{100 * (f1_ - f2_):+.2f} macroF1 points")

p = PCA(n_components=NDIM, svd_solver="randomized", random_state=0).fit(Xs)
print(f"  -> PCA-{NDIM} retains {p.explained_variance_ratio_.sum():.1%} of variance")

# ---------------- crop level ----------------
rows = list(csv.DictReader(open(OUT + r"\tiles_manifest.csv", encoding="utf-8")))
seen = {}
for i, r in enumerate(rows):
    seen.setdefault(r["path"], []).append(i)
paths = list(seen)
Xc = np.zeros((len(paths), 4096), np.float32)
yc = np.zeros(len(paths), np.int16)
gc = np.zeros(len(paths), np.int32)
for j, k in enumerate(paths):
    ix = seen[k]
    Xc[j] = np.asarray(X[ix], dtype=np.float32).mean(0)
    yc[j], gc[j] = y[ix[0]], g[ix[0]]
Xc = l2(Xc)
print(f"\nCROP LEVEL  ({len(paths):,} crops, {len(np.unique(gc))} sources)")
a3, f3_ = evaluate(Xc, yc, gc, None, "crop-pooled, full 4096-d")
a4, f4_ = evaluate(Xc, yc, gc, NDIM, f"crop-pooled, PCA-{NDIM}")
print(f"  -> PCA cost at crop level: {100 * (a3 - a4):+.2f} acc points")

print("\nNOTE: tile and crop blocks are different units of evaluation; "
      "compare within a block, not across.")
