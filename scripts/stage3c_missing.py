"""
STAGE 3C - the two LOSO models the Stage 3 run never reached.

    python stage3c_missing.py

Stage 3's Phase C picks the top 5 of Phase B by SOURCE macro-F1 and runs them
under LeaveOneGroupOut.  That list was:

    1 LDA          pca256     0.5407   -> ran
    2 CatBoost     pca256     0.5399   -> ran
    3 ExtraTrees   pca256     0.5398   -> ran
    4 SVC_rbf_C10  full4096   0.5341   -> MISSING   (this script)
    5 LightGBM     pca256     0.5287   -> MISSING   (this script)

The process died after #3.  Everything here - model hyper-parameters, PCA
handling, pooling, voting, metrics - is copied verbatim from
stage3_crop_pooled.py so the new rows are directly comparable with the old
ones.  Results append to the SAME results_stage3_crop.csv and
confusion_stage3.txt.

Timing note: Stage 3 logged 8.7 h for ExtraTrees LOSO at 196 s/fit against
5 s/fit in its own 5-fold run - wall-clock that almost certainly includes the
laptop sleeping.  This script stamps every 10th fold with the wall-clock time,
so any such gap is visible in the log instead of being silently folded into
the total.
"""
import csv, json, os, time
from datetime import datetime
from collections import Counter

import numpy as np
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                             confusion_matrix, classification_report)
from sklearn.svm import SVC

# ==================== CONFIG (identical to Stage 3) ====================
OUT  = r"C:\Users\sohan\OneDrive\Documents\Projects\Project Palm\alexnet\features_v2"
NDIM = 256
JOBS = 6
RESULTS = os.path.join(OUT, "results_stage3_crop.csv")
CONFUSE = os.path.join(OUT, "confusion_stage3.txt")

# ==================== LOAD cached Phase A ====================
Xc = np.load(os.path.join(OUT, "Xcrop.npy"))
yc = np.load(os.path.join(OUT, "ycrop.npy"))
gc = np.load(os.path.join(OUT, "gcrop.npy"))
classes = json.load(open(os.path.join(OUT, "classes.json")))
print(f"crops {Xc.shape}  sources {len(np.unique(gc))}  classes {classes}\n",
      flush=True)

# ==================== MODELS (verbatim from Stage 3) ====================
MODELS = [
    ("SVC_rbf_C10", "full4096",
     SVC(C=10.0, kernel="rbf", gamma="scale",
         class_weight="balanced", probability=True, random_state=0)),
]
# LightGBM is deliberately NOT built here any more.  Its loso159 row landed
# 2026-10-26 16:52 (source macro-F1 0.5438) and is already in
# results_stage3_crop.csv; re-running it would append a duplicate row to both
# the CSV and the confusion file and burn another 41 min.  SVC_rbf_C10 on
# full4096 is now the only run this script still owes.


# ==================== HELPERS (verbatim) ====================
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
    for k, (tr, te) in enumerate(splits):
        Xtr, Xte = Xall[tr], Xall[te]
        if feats == "pca256":
            p = PCA(n_components=min(NDIM, len(tr) - 1),
                    svd_solver="randomized", random_state=0)
            Xtr = p.fit_transform(Xtr)                 # train fold only
            Xte = p.transform(Xte)
            Xtr = Xtr / (np.linalg.norm(Xtr, axis=1, keepdims=True) + 1e-6)
            Xte = Xte / (np.linalg.norm(Xte, axis=1, keepdims=True) + 1e-6)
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
        # wall-clock stamp so a sleep/throttle gap is visible in the log
        if (k + 1) % 10 == 0 or k + 1 == len(splits):
            el = time.time() - t0
            print(f"   fold {k + 1}/{len(splits)}  {el:.0f}s elapsed  "
                  f"{el / (k + 1):.1f}s/fold  "
                  f"[{datetime.now():%H:%M:%S}]", flush=True)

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


# ==================== RUN ====================
loso = list(LeaveOneGroupOut().split(Xc, yc, gc))
print(f"LeaveOneGroupOut: {len(loso)} folds\n", flush=True)

# Single model now: SVC_rbf_C10.  The sort key is kept so the file still
# matches Stage 3 if LightGBM is ever re-added.
for name, feats, mdl in sorted(MODELS, key=lambda m: m[0] != "LightGBM"):
    print(f"=== LOSO {name} [{feats}] ===  started {datetime.now():%H:%M:%S}",
          flush=True)
    try:
        run(mdl, name, feats, "loso159", loso, Xc)
    except Exception as e:
        print(f"   !! {type(e).__name__}: {e}\n")
    print(flush=True)

print("done.")
print("results  :", RESULTS)
print("confusion:", CONFUSE)
print("\nPhase C reference: LDA 0.5535 | CatBoost 0.5409 | ExtraTrees 0.5723")
