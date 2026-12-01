"""
STAGE 3 - crop-pooled features.

    python stage3_crop_pooled.py

One vector per cropped leaf: L2-normalise each tile, average the tiles of that
crop, L2-normalise again.  3,368 x 4096 is only 55 MB, so at this size EVERY
model fits - including the two that were impossible before:

  * SVM-RBF          (kernel is 3368^2 = 91 MB, not 58071^2 = 27 GB)
  * LeaveOneGroupOut (159 folds, the honest headline number)

It also fixes the Stacking bug from Stage 2: sklearn's StackingClassifier
builds meta-features with NON-grouped inner CV, so crops of one manuscript land
on both sides of the inner split and the meta-learner trains on leaked base
predictions.  GroupStacking below does the out-of-fold prediction itself with
StratifiedGroupKFold.

PHASE B = 5-fold grouped CV over every model x {full 4096-d, PCA-256}.
PHASE C = LeaveOneGroupOut on the best few models from Phase B.

Results append after every model, so Ctrl-C keeps what finished.
"""
import csv, json, time, os
import numpy as np
from collections import Counter

from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedGroupKFold, LeaveOneGroupOut
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                             confusion_matrix, classification_report)
from sklearn.linear_model import RidgeClassifier, LogisticRegression
from sklearn.svm import LinearSVC, SVC
from sklearn.neighbors import NearestCentroid, KNeighborsClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (RandomForestClassifier, ExtraTreesClassifier,
                              AdaBoostClassifier,
                              HistGradientBoostingClassifier, VotingClassifier)
from sklearn.neural_network import MLPClassifier

# ========================= CONFIG =========================
OUT   = r"C:\Users\sohan\OneDrive\Documents\Projects\Project Palm\alexnet\features_v2"
FOLDS = 5
NDIM  = 256
JOBS  = 6
TOP_FOR_LOSO = 5          # how many Phase-B winners get the 159-fold treatment
RESULTS = os.path.join(OUT, "results_stage3_crop.csv")
CONFUSE = os.path.join(OUT, "confusion_stage3.txt")

# ============ PHASE A: build / cache the crop-pooled matrix ============
XC = os.path.join(OUT, "Xcrop.npy")
if os.path.exists(XC):
    print("using cached Xcrop.npy")
    Xc = np.load(XC)
    yc = np.load(os.path.join(OUT, "ycrop.npy"))
    gc = np.load(os.path.join(OUT, "gcrop.npy"))
else:
    print("pooling tiles -> crops ...", flush=True)
    Xmm = np.load(os.path.join(OUT, "X.npy"), mmap_mode="r")
    y = np.load(os.path.join(OUT, "y.npy")).astype(np.int64)
    g = np.load(os.path.join(OUT, "groups.npy")).astype(np.int64)
    rows = list(csv.DictReader(open(os.path.join(OUT, "tiles_manifest.csv"),
                                    encoding="utf-8")))
    byc = {}
    for i, r in enumerate(rows):
        byc.setdefault(r["path"], []).append(i)
    Xc = np.zeros((len(byc), 4096), np.float32)
    yc = np.zeros(len(byc), np.int64)
    gc = np.zeros(len(byc), np.int64)
    for j, (path, ix) in enumerate(byc.items()):
        b = np.asarray(Xmm[ix], dtype=np.float32)
        b /= (np.linalg.norm(b, axis=1, keepdims=True) + 1e-6)   # per tile
        Xc[j] = b.mean(0)
        yc[j], gc[j] = y[ix[0]], g[ix[0]]
    Xc /= (np.linalg.norm(Xc, axis=1, keepdims=True) + 1e-6)     # then pooled
    np.save(XC, Xc)
    np.save(os.path.join(OUT, "ycrop.npy"), yc)
    np.save(os.path.join(OUT, "gcrop.npy"), gc)
    print(f"cached -> {XC}")

classes = json.load(open(os.path.join(OUT, "classes.json")))
print(f"crops {Xc.shape}  sources {len(np.unique(gc))}  classes {classes}\n")


# ========================= grouped stacking =========================
class GroupStacking:
    """Stacking whose meta-features come from GROUP-aware out-of-fold
    predictions.  sklearn's StackingClassifier cannot do this - it has no way
    to pass `groups` into its internal CV - which is why it scored 0.43 in
    Stage 2 while its own members scored 0.52-0.56."""

    def __init__(self, bases, final, inner=3):
        self.bases, self.final, self.inner = bases, final, inner

    def fit(self, X, y, groups=None):
        cvi = StratifiedGroupKFold(n_splits=self.inner, shuffle=True,
                                   random_state=0)
        ncls = len(np.unique(y))
        meta = np.zeros((len(X), len(self.bases) * ncls), np.float32)
        for tr, te in cvi.split(X, y, groups):
            col = 0
            for _, est in self.bases:
                e = clone(est).fit(X[tr], y[tr])
                p = e.predict_proba(X[te])
                meta[np.ix_(te, range(col, col + p.shape[1]))] = p
                col += p.shape[1]
        self.fitted_ = [(n, clone(e).fit(X, y)) for n, e in self.bases]
        self.final_ = clone(self.final).fit(meta, y)
        return self

    def _meta(self, X):
        return np.hstack([e.predict_proba(X) for _, e in self.fitted_])

    def predict(self, X):
        return self.final_.predict(self._meta(X))

    def predict_proba(self, X):
        return self.final_.predict_proba(self._meta(X))


def build_models():
    m = [
        ("NearestCentroid",    NearestCentroid()),
        ("LDA",                LinearDiscriminantAnalysis()),
        ("RidgeClassifier",    RidgeClassifier(alpha=1.0,
                                               class_weight="balanced")),
        ("LogisticRegression", LogisticRegression(max_iter=3000,
                                                  class_weight="balanced")),
        ("LinearSVC",          LinearSVC(C=1.0, class_weight="balanced",
                                         dual=False, max_iter=5000)),
        # the headline additions - impossible at tile level
        ("SVC_rbf_C1",         SVC(C=1.0, kernel="rbf", gamma="scale",
                                   class_weight="balanced", probability=True,
                                   random_state=0)),
        ("SVC_rbf_C10",        SVC(C=10.0, kernel="rbf", gamma="scale",
                                   class_weight="balanced", probability=True,
                                   random_state=0)),
        ("SVC_poly3",          SVC(C=1.0, kernel="poly", degree=3,
                                   gamma="scale", class_weight="balanced",
                                   probability=True, random_state=0)),
        ("KNN_cosine_k5",      KNeighborsClassifier(5, metric="cosine",
                                                    algorithm="brute",
                                                    n_jobs=JOBS)),
        ("KNN_cosine_k15",     KNeighborsClassifier(15, metric="cosine",
                                                    algorithm="brute",
                                                    n_jobs=JOBS)),
        ("DecisionTree",       DecisionTreeClassifier(max_depth=20,
                                                      class_weight="balanced",
                                                      random_state=0)),
        ("RandomForest",       RandomForestClassifier(500, n_jobs=JOBS,
                                                      class_weight="balanced",
                                                      random_state=0)),
        ("ExtraTrees",         ExtraTreesClassifier(500, n_jobs=JOBS,
                                                    class_weight="balanced",
                                                    random_state=0)),
        ("AdaBoost",           AdaBoostClassifier(n_estimators=300,
                                                  random_state=0)),
        ("HistGradientBoosting", HistGradientBoostingClassifier(
            max_iter=300, random_state=0)),
        ("MLP_512",            MLPClassifier((512,), max_iter=400,
                                             early_stopping=True,
                                             random_state=0)),
    ]
    try:
        from xgboost import XGBClassifier
        m.append(("XGBoost", XGBClassifier(n_estimators=400, max_depth=6,
                                           learning_rate=0.08,
                                           tree_method="hist", n_jobs=JOBS,
                                           verbosity=0, random_state=0)))
    except ImportError:
        print("! xgboost missing")
    try:
        from lightgbm import LGBMClassifier
        m.append(("LightGBM", LGBMClassifier(n_estimators=400, num_leaves=63,
                                             n_jobs=JOBS, verbose=-1,
                                             class_weight="balanced",
                                             random_state=0)))
    except ImportError:
        print("! lightgbm missing  (pip install lightgbm)")
    try:
        from catboost import CatBoostClassifier
        m.append(("CatBoost", CatBoostClassifier(iterations=400, depth=6,
                                                 learning_rate=0.08, verbose=0,
                                                 thread_count=JOBS,
                                                 random_seed=0)))
    except ImportError:
        print("! catboost missing  (pip install catboost)")

    bases = [("lr", LogisticRegression(max_iter=3000,
                                       class_weight="balanced")),
             ("rf", RandomForestClassifier(500, n_jobs=JOBS, random_state=0)),
             ("hgb", HistGradientBoostingClassifier(max_iter=300,
                                                    random_state=0))]
    m.append(("Voting_soft", VotingClassifier(bases, voting="soft", n_jobs=1)))
    m.append(("GroupStacking", GroupStacking(
        bases, LogisticRegression(max_iter=3000))))
    return m


# ========================= helpers =========================
def write_row(r):
    new = not os.path.exists(RESULTS)
    with open(RESULTS, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["model", "features", "cv", "level", "accuracy",
                        "macro_f1", "roc_auc", "train_acc", "seconds"])
        w.writerow(r)


def srcvote(pred, grp):
    return {s: Counter(pred[grp == s].tolist()).most_common(1)[0][0]
            for s in np.unique(grp)}


def run(model, name, feats, cvname, splits, Xall, store_conf=True):
    t0 = time.time()
    cp, ct, sp, st, tra, proba, ptrue = [], [], [], [], [], [], []
    for tr, te in splits:
        Xtr, Xte = Xall[tr], Xall[te]
        if feats == "pca256":
            p = PCA(n_components=min(NDIM, len(tr) - 1),
                    svd_solver="randomized", random_state=0)
            Xtr = p.fit_transform(Xtr)                 # train fold only
            Xte = p.transform(Xte)
            Xtr = Xtr / (np.linalg.norm(Xtr, axis=1, keepdims=True) + 1e-6)
            Xte = Xte / (np.linalg.norm(Xte, axis=1, keepdims=True) + 1e-6)
        if isinstance(model, GroupStacking):
            est = GroupStacking(model.bases, model.final, model.inner)
            est.fit(Xtr, yc[tr], groups=gc[tr])
        else:
            est = clone(model).fit(Xtr, yc[tr])
        pr = np.asarray(est.predict(Xte)).astype(np.int64).ravel()
        cp.append(pr)
        ct.append(yc[te])
        tra.append(accuracy_score(
            yc[tr], np.asarray(est.predict(Xtr)).astype(np.int64).ravel()))
        if hasattr(est, "predict_proba"):
            try:
                proba.append(est.predict_proba(Xte))
                ptrue.append(yc[te])
            except Exception:
                pass
        sv = srcvote(pr, gc[te])
        stv = {s: int(yc[te][gc[te] == s][0]) for s in np.unique(gc[te])}
        sp += [sv[s] for s in sv]
        st += [stv[s] for s in sv]

    secs = time.time() - t0
    cp, ct = np.concatenate(cp), np.concatenate(ct)
    sp, st = np.array(sp), np.array(st)
    auc = ""
    if proba:
        try:
            auc = "%.4f" % roc_auc_score(np.concatenate(ptrue),
                                         np.vstack(proba),
                                         multi_class="ovr", average="macro")
        except Exception:
            auc = ""
    ta = float(np.mean(tra))
    for level, pp, tt in [("crop", cp, ct), ("source", sp, st)]:
        a, f = accuracy_score(tt, pp), f1_score(tt, pp, average="macro")
        write_row([name, feats, cvname, level, f"{a:.4f}", f"{f:.4f}",
                   auc if level == "crop" else "",
                   f"{ta:.4f}" if level == "crop" else "", f"{secs:.1f}"])
        print(f"   {level:<7} acc {a:.4f}  macroF1 {f:.4f}"
              + (f"  AUC {auc}" if level == "crop" and auc else ""))
    print(f"   train {ta:.4f}   {secs:.0f}s", flush=True)

    if store_conf:
        with open(CONFUSE, "a", encoding="utf-8") as f:
            f.write(f"\n===== {name} | {feats} | {cvname} "
                    f"(SOURCE, n={len(st)}) =====\n")
            f.write(str(confusion_matrix(st, sp)) + "\n")
            f.write(classification_report(st, sp, target_names=classes,
                                          zero_division=0))
    return accuracy_score(st, sp), f1_score(st, sp, average="macro")


# ========================= PHASE B =========================
cv5 = list(StratifiedGroupKFold(n_splits=FOLDS, shuffle=True,
                                random_state=0).split(Xc, yc, gc))
print(f"PHASE B - {FOLDS}-fold grouped CV, crop level\n")
score = {}
for feats in ("full4096", "pca256"):
    print(f"########## features = {feats} ##########")
    for name, mdl in build_models():
        print(f"=== {name} [{feats}] ===", flush=True)
        try:
            a, f = run(mdl, name, feats, "group5", cv5, Xc)
            score[(name, feats)] = f
        except Exception as e:
            print(f"   !! {type(e).__name__}: {e}\n")
    print()

# ========================= PHASE C =========================
best = sorted(score, key=score.get, reverse=True)[:TOP_FOR_LOSO]
print(f"\nPHASE C - LeaveOneGroupOut (159 folds) on top {len(best)}:")
for n, f in best:
    print(f"   {n} [{f}]  macroF1 {score[(n, f)]:.4f}")
print()
loso = list(LeaveOneGroupOut().split(Xc, yc, gc))
lookup = dict(build_models())
for name, feats in best:
    print(f"=== LOSO {name} [{feats}] ===", flush=True)
    try:
        run(lookup[name], name, feats, "loso159", loso, Xc)
    except Exception as e:
        print(f"   !! {type(e).__name__}: {e}\n")

print("\ndone.")
print("results  :", RESULTS)
print("confusion:", CONFUSE)
print("\nchance 0.250 | Stage 1 best 0.5094 | Stage 2 best 0.5597")
