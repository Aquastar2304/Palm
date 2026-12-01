"""
STAGE 2 - PCA-256 tiles.

    python stage2_pca256.py

Phase A fits IncrementalPCA(256) INSIDE each training fold (never on the test
fold - that would leak) and caches the projections to pca_folds.npz.  Phase B
then sweeps every model over those cached projections, so PCA is paid for once
rather than once per model.

At 256 dimensions a fold is ~47 MB, which is what makes trees, boosting, KNN
and the MLP possible here when they were not in Stage 1.

Delete pca_folds.npz to force Phase A to recompute.
Results append after EVERY model, so Ctrl-C keeps what already finished.
"""
import csv, json, time, os
import numpy as np
from collections import Counter

from sklearn.decomposition import IncrementalPCA
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (accuracy_score, f1_score, confusion_matrix,
                             classification_report)
from sklearn.linear_model import RidgeClassifier, LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.neighbors import NearestCentroid, KNeighborsClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (RandomForestClassifier, ExtraTreesClassifier,
                              AdaBoostClassifier,
                              HistGradientBoostingClassifier,
                              VotingClassifier, StackingClassifier)
from sklearn.neural_network import MLPClassifier

# ========================= CONFIG =========================
OUT   = r"C:\Users\sohan\OneDrive\Documents\Projects\Project Palm\alexnet\features_v2"
FOLDS = 5
NDIM  = 256
JOBS  = 6            # safe at 256-d; never use -1 on this machine
CACHE   = os.path.join(OUT, "pca_folds.npz")
RESULTS = os.path.join(OUT, "results_stage2_pca256.csv")
CONFUSE = os.path.join(OUT, "confusion_stage2.txt")

# ========================= LOAD =========================
print("loading ...", flush=True)
Xmm = np.load(os.path.join(OUT, "X.npy"), mmap_mode="r")
y   = np.load(os.path.join(OUT, "y.npy")).astype(np.int64)
g   = np.load(os.path.join(OUT, "groups.npy")).astype(np.int64)
classes = json.load(open(os.path.join(OUT, "classes.json")))

rows = list(csv.DictReader(open(os.path.join(OUT, "tiles_manifest.csv"),
                               encoding="utf-8")))
crop_of, seen = np.zeros(len(y), np.int32), {}
for i, r in enumerate(rows):
    crop_of[i] = seen.setdefault(r["path"], len(seen))
print(f"tiles {Xmm.shape}  crops {len(seen)}  classes {classes}")

cv = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=0)
splits = list(cv.split(np.zeros(len(y)), y, g))   # same seed as Stage 1

# ==================== PHASE A: cached per-fold PCA ====================
if os.path.exists(CACHE):
    print(f"using cached {os.path.basename(CACHE)}")
else:
    print(f"fitting IncrementalPCA({NDIM}) per fold - a few minutes each\n")
    store = {}
    for fi, (tr, te) in enumerate(splits):
        t0 = time.time()
        p = IncrementalPCA(n_components=NDIM, batch_size=2048)
        for i in range(0, len(tr), 2048):              # fit on TRAIN only
            b = np.asarray(Xmm[tr[i:i + 2048]], dtype=np.float32)
            b /= (np.linalg.norm(b, axis=1, keepdims=True) + 1e-6)
            if len(b) >= NDIM:
                p.partial_fit(b)

        def project(ix, _p=p):
            o = np.empty((len(ix), NDIM), np.float32)
            for i in range(0, len(ix), 2048):
                b = np.asarray(Xmm[ix[i:i + 2048]], dtype=np.float32)
                b /= (np.linalg.norm(b, axis=1, keepdims=True) + 1e-6)
                o[i:i + 2048] = _p.transform(b)
            o /= (np.linalg.norm(o, axis=1, keepdims=True) + 1e-6)
            return o

        store[f"f{fi}_tr_idx"] = tr
        store[f"f{fi}_te_idx"] = te
        store[f"f{fi}_Xtr"] = project(tr)
        store[f"f{fi}_Xte"] = project(te)
        print(f"  fold {fi + 1}/{FOLDS}  var kept "
              f"{p.explained_variance_ratio_.sum():.1%}  "
              f"[{time.time() - t0:.0f}s]", flush=True)
    np.savez(CACHE, **store)
    print(f"cached -> {CACHE}\n")

z = np.load(CACHE)
FOLDDATA = [(z[f"f{i}_tr_idx"], z[f"f{i}_te_idx"],
             z[f"f{i}_Xtr"], z[f"f{i}_Xte"]) for i in range(FOLDS)]

# ========================= MODELS =========================
MODELS = [
    ("NearestCentroid",    lambda: NearestCentroid()),
    ("LDA",                lambda: LinearDiscriminantAnalysis()),
    ("RidgeClassifier",    lambda: RidgeClassifier(alpha=1.0,
                                                   class_weight="balanced")),
    ("LogisticRegression", lambda: LogisticRegression(max_iter=2000,
                                                      class_weight="balanced")),
    ("LinearSVC",          lambda: LinearSVC(C=1.0, class_weight="balanced",
                                             dual=False, max_iter=5000)),
    ("KNN_cosine_k5",      lambda: KNeighborsClassifier(5, metric="cosine",
                                                        algorithm="brute",
                                                        n_jobs=JOBS)),
    ("KNN_cosine_k15",     lambda: KNeighborsClassifier(15, metric="cosine",
                                                        algorithm="brute",
                                                        n_jobs=JOBS)),
    ("DecisionTree",       lambda: DecisionTreeClassifier(
        max_depth=20, class_weight="balanced", random_state=0)),
    ("RandomForest",       lambda: RandomForestClassifier(
        300, n_jobs=JOBS, class_weight="balanced", random_state=0)),
    ("ExtraTrees",         lambda: ExtraTreesClassifier(
        300, n_jobs=JOBS, class_weight="balanced", random_state=0)),
    ("AdaBoost",           lambda: AdaBoostClassifier(n_estimators=200,
                                                      random_state=0)),
    ("HistGradientBoosting", lambda: HistGradientBoostingClassifier(
        max_iter=300, random_state=0)),
    ("MLP_512",            lambda: MLPClassifier((512,), max_iter=60,
                                                 early_stopping=True,
                                                 random_state=0)),
]

try:
    from xgboost import XGBClassifier
    MODELS.append(("XGBoost", lambda: XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.1, tree_method="hist",
        n_jobs=JOBS, verbosity=0, random_state=0)))
except ImportError:
    print("! xgboost not installed - skipping   (pip install xgboost)")

try:
    from lightgbm import LGBMClassifier
    MODELS.append(("LightGBM", lambda: LGBMClassifier(
        n_estimators=300, num_leaves=63, n_jobs=JOBS, verbose=-1,
        class_weight="balanced", random_state=0)))
except ImportError:
    print("! lightgbm not installed - skipping  (pip install lightgbm)")

try:
    from catboost import CatBoostClassifier
    MODELS.append(("CatBoost", lambda: CatBoostClassifier(
        iterations=300, depth=6, learning_rate=0.1, verbose=0,
        thread_count=JOBS, random_seed=0)))
except ImportError:
    print("! catboost not installed - skipping  (pip install catboost)")

# ensembles last - they refit their members, so they cost the most
MODELS.append(("Voting_soft", lambda: VotingClassifier(
    [("lr", LogisticRegression(max_iter=2000, class_weight="balanced")),
     ("rf", RandomForestClassifier(300, n_jobs=JOBS, random_state=0)),
     ("hgb", HistGradientBoostingClassifier(max_iter=300, random_state=0))],
    voting="soft", n_jobs=1)))
MODELS.append(("Stacking", lambda: StackingClassifier(
    [("lr", LogisticRegression(max_iter=2000, class_weight="balanced")),
     ("rf", RandomForestClassifier(300, n_jobs=JOBS, random_state=0)),
     ("hgb", HistGradientBoostingClassifier(max_iter=300, random_state=0))],
    final_estimator=LogisticRegression(max_iter=2000), cv=3, n_jobs=1)))


# ========================= HELPERS =========================
def vote(pred, key):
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


# ========================= PHASE B: sweep =========================
print(f"\n{FOLDS}-fold StratifiedGroupKFold by source, {NDIM}-d features\n")
for name, make in MODELS:
    t0 = time.time()
    print(f"=== {name} ===", flush=True)
    tl_p, tl_t, cr_p, cr_t, sr_p, sr_t, tr_acc = [], [], [], [], [], [], []
    try:
        for fi, (tr, te, Xtr, Xte) in enumerate(FOLDDATA):
            clf = make().fit(Xtr, y[tr])
            p = np.asarray(clf.predict(Xte)).astype(np.int64).ravel()
            tl_p.append(p)
            tl_t.append(y[te])
            tr_acc.append(accuracy_score(
                y[tr], np.asarray(clf.predict(Xtr)).astype(np.int64).ravel()))

            c_of, g_te, y_te = crop_of[te], g[te], y[te]
            cvote, ctrue = vote(p, c_of), truth(y_te, c_of)
            cr_p += [cvote[k] for k in cvote]
            cr_t += [ctrue[k] for k in cvote]
            bysrc = {}
            for k in cvote:
                bysrc.setdefault(int(g_te[c_of == k][0]), []).append(cvote[k])
            svote = {s: Counter(v).most_common(1)[0][0]
                     for s, v in bysrc.items()}
            strue = truth(y_te, g_te)
            sr_p += [svote[s] for s in svote]
            sr_t += [strue[s] for s in svote]
            print(f"   fold {fi + 1}/{FOLDS} ({time.time() - t0:.0f}s)",
                  flush=True)
    except Exception as e:
        print(f"   !! {type(e).__name__}: {e} - skipping {name}\n")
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
print("\nchance = 0.250.  Stage 1 best was LinearSVC, source acc 0.5094")
