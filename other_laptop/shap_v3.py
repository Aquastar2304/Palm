# -*- coding: utf-8 -*-
"""SHAP for the merged-dataset (345 manuscript) models.

    python shap_v3.py                    both analyses
    python shap_v3.py --only dct
    python shap_v3.py --only dinov2 --crops 120

TWO ANALYSES, BECAUSE ONE OF THEM CANNOT ANSWER THE QUESTION ALONE

A. The 0.769 model: DINOv2 -> PCA -> L2 -> SVC.  This is the model we report,
   so it is the one that has to be explained.  But its inputs are 1536
   anonymous DINOv2 dimensions, and after PCA they are 256 anonymous
   components.  SHAP will faithfully say "component 7 pushed this manuscript
   toward Tantra" - and no reader can do anything with that.  So each
   important component is paired with EXEMPLAR TILES, the crops scoring
   highest and lowest on it.  That is what turns a component index into
   something you can look at and name.

B. The DCT model.  All 198 of its features have names and physical meanings -
   line pitch, vertical ruling, diagonal energy.  TreeSHAP on a gradient
   boosting model is exact rather than sampled, and it produces the plot that
   explains the TASK rather than merely the model.

HONESTY ABOUT WHAT IS BEING EXPLAINED

Both models are trained on fold 0 of the same seed-0 StratifiedGroupKFold
split that run_v3.py reports, using that fold's own chosen hyperparameters,
and both are explained on the held-out manuscripts of that fold.  So the
attributions describe a model making predictions on manuscripts it has never
seen - not a model reciting its training set.

SHAP explains the model, not the world.  A feature can rank high because it
is genuinely discriminative or because it correlates with something that is;
these plots describe what the classifier uses, and nothing here establishes
that the DCT bands CAUSE the class.
"""
import os
import sys
import json
import time
import argparse

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("PALM_DATA", os.path.join(HERE, "data_merged"))
sys.path.insert(0, HERE)
import pipeline  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

SEED = 0
FOLD = 0
OUTDIR = os.path.join(HERE, "results", "shap")
REPORT = os.path.join(HERE, "results", "shap_report.txt")

# exactly what fold 0 of seed 0 chose in run_v3.py
DINO_PARAMS = {"n_components": 256, "C": 10, "gamma": 0.1}

_lines = []


def say(msg=""):
    print(msg)
    _lines.append(msg)


def l2(X):
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(n, 1e-12)


def fold_split(X, yc, gc):
    from sklearn.model_selection import StratifiedGroupKFold
    sp = list(StratifiedGroupKFold(
        5, shuffle=True, random_state=SEED).split(X, yc, gc))
    return sp[FOLD]


def manuscript_score(prob, yc, gc, idx):
    """Crop probabilities -> manuscript macro-F1, exactly as run_v3.py does."""
    from sklearn.metrics import f1_score
    g = gc[idx]
    srcs = np.unique(g)
    yt = np.array([yc[idx][g == s][0] for s in srcs])
    pv = np.array([prob[g == s].mean(0).argmax() for s in srcs])
    return f1_score(yt, pv, average="macro"), len(srcs)


def topk_table(mabs, names, classes, k=15):
    """mabs: (features, classes) mean |SHAP|.  Printed as a ranked table."""
    overall = mabs.mean(axis=1)
    order = np.argsort(-overall)[:k]
    w = max(len(names[i]) for i in order) + 2
    head = ("  %-*s %9s" % (w, "feature", "mean|SHAP|")
            + "".join("%12s" % c for c in classes))
    say(head)
    say("  " + "-" * (len(head) - 2))
    for i in order:
        say("  %-*s %9.4f" % (w, names[i], overall[i])
            + "".join("%12.4f" % v for v in mabs[i]))
    return order


# --------------------------------------------------------------------------
# A.  the reported model: DINOv2 -> PCA -> SVC
# --------------------------------------------------------------------------
def dinov2_shap(n_explain, n_bg, n_exemplar):
    import shap
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import Normalizer
    from sklearn.svm import SVC

    t0 = time.time()
    spec = pipeline.load_spec("dinov2_v3")
    X = l2(np.load(os.path.join(spec.FOLDER, "Xcrop.npy")).astype(np.float64))
    y, g, yc, gc, classes = pipeline.load_labels()
    tr, te = fold_split(X, yc, gc)

    say()
    say("=" * 74)
    say("A.  SHAP for the reported model   DINOv2 -> PCA(%d) -> L2 -> SVC"
        % DINO_PARAMS["n_components"])
    say("=" * 74)
    say("  crops %d train / %d test     params %s"
        % (len(tr), len(te), DINO_PARAMS))

    pca = PCA(n_components=DINO_PARAMS["n_components"],
              svd_solver="randomized", random_state=SEED).fit(X[tr])
    Ztr, Zte = pca.transform(X[tr]), pca.transform(X[te])
    nz = Normalizer().fit(Ztr)
    svc = SVC(kernel="rbf", C=DINO_PARAMS["C"], gamma=DINO_PARAMS["gamma"],
              probability=True,
              random_state=SEED).fit(nz.transform(Ztr), yc[tr])

    prob = svc.predict_proba(nz.transform(Zte))
    f1, nms = manuscript_score(prob, yc, gc, te)
    say("  this fold's held-out macro-F1: %.4f over %d manuscripts" % (f1, nms))
    say("  (run_v3.py reports 0.7703 averaged over all five folds)")

    rng = np.random.default_rng(SEED)
    n_explain = min(n_explain, len(Zte))
    pick = rng.choice(len(Zte), n_explain, replace=False)

    say("  KernelSHAP: %d background points, %d crops explained, %d features"
        % (n_bg, n_explain, Zte.shape[1]))
    say("  (sampled, not exact - KernelSHAP approximates for a non-tree model)")

    bg = shap.kmeans(Ztr, n_bg)
    expl = shap.KernelExplainer(
        lambda Z: svc.predict_proba(nz.transform(Z)), bg)
    sv = expl.shap_values(Zte[pick], silent=True)
    sv = np.stack(sv, axis=-1) if isinstance(sv, list) else np.asarray(sv)
    if sv.ndim == 2:
        sv = sv[:, :, None]

    mabs = np.abs(sv).mean(axis=0)                     # (components, classes)
    names = ["PC%d" % (i + 1) for i in range(sv.shape[1])]

    say()
    say("  top principal components by mean |SHAP|:")
    order = topk_table(mabs, names, classes, k=12)

    share = np.sort(mabs.mean(axis=1))[::-1]
    tot = share.sum() + 1e-12
    say()
    say("  concentration: top 10 components carry %.1f%% of all attribution, "
        "top 50 carry %.1f%%"
        % (100 * share[:10].sum() / tot, 100 * share[:50].sum() / tot))

    os.makedirs(OUTDIR, exist_ok=True)
    plt.figure(figsize=(8, 5))
    k = 20
    idx = np.argsort(-mabs.mean(axis=1))[:k][::-1]
    bottom = np.zeros(k)
    for ci, cname in enumerate(classes):
        plt.barh([names[i] for i in idx], mabs[idx, ci], left=bottom,
                 label=cname)
        bottom = bottom + mabs[idx, ci]
    plt.xlabel("mean |SHAP| (stacked over classes)")
    plt.title("DINOv2 model - attribution by principal component")
    plt.legend()
    plt.tight_layout()
    p = os.path.join(OUTDIR, "dinov2_pca_shap_bar.png")
    plt.savefig(p, dpi=150)
    plt.close()
    say("  wrote %s" % p)

    _exemplars(pca, X, order[:3], n_exemplar)
    say("  section A done in %.1f min" % ((time.time() - t0) / 60))


def _exemplars(pca, X, comps, n):
    """A component index means nothing until you see what scores high on it."""
    from PIL import Image
    man = pipeline.load_manifest()
    paths = list(pipeline.crop_groups(man).keys())
    Z = pca.transform(X)
    W = 420

    for c in comps:
        o = np.argsort(Z[:, c])
        sel = list(o[-n:][::-1]) + list(o[:n])
        tiles, labs = [], []
        for j in sel:
            fp = os.path.join(pipeline.DATA, paths[j].replace("/", os.sep))
            try:
                with Image.open(fp) as im:
                    im = im.convert("RGB")
                    h = max(1, int(im.size[1] * W / im.size[0]))
                    tiles.append(im.resize((W, min(h, 160))))
            except Exception:                           # noqa: BLE001
                continue
            labs.append("%+.2f  %s" % (Z[j, c], paths[j]))
        if not tiles:
            continue
        H = sum(t.size[1] for t in tiles) + 4 * len(tiles)
        sheet = Image.new("RGB", (W, H), "white")
        yy = 0
        for t in tiles:
            sheet.paste(t, (0, yy))
            yy += t.size[1] + 4
        p = os.path.join(OUTDIR, "pc%03d_exemplars.jpg" % (c + 1))
        sheet.save(p, quality=88)
        say("  PC%d exemplars -> %s" % (c + 1, p))
        for lab in labs[:n]:
            say("      high  %s" % lab)
        for lab in labs[n:]:
            say("      low   %s" % lab)


# --------------------------------------------------------------------------
# B.  the interpretable model: named DCT features
# --------------------------------------------------------------------------
def dct_shap():
    import shap
    import lightgbm as lgb

    t0 = time.time()
    spec = pipeline.load_spec("dct_v3")
    xc = os.path.join(spec.FOLDER, "Xcrop.npy")
    if not os.path.exists(xc):
        say("  dct_v3 not built yet - run `python dct.py` first.  Skipping B.")
        return
    X = np.load(xc).astype(np.float64)
    names = json.load(open(os.path.join(spec.FOLDER, "feature_names.json"),
                           encoding="utf-8"))
    y, g, yc, gc, classes = pipeline.load_labels()
    tr, te = fold_split(X, yc, gc)

    say()
    say("=" * 74)
    say("B.  SHAP over named DCT features   LightGBM, TreeSHAP (exact)")
    say("=" * 74)
    say("  %d features, %d train / %d test crops"
        % (X.shape[1], len(tr), len(te)))

    m = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05,
                           num_leaves=31, subsample=0.8, subsample_freq=1,
                           colsample_bytree=0.7, random_state=SEED, verbose=-1)
    m.fit(X[tr], yc[tr])
    f1, nms = manuscript_score(m.predict_proba(X[te]), yc, gc, te)
    say("  this fold's held-out macro-F1: %.4f over %d manuscripts" % (f1, nms))

    sv = shap.TreeExplainer(m).shap_values(X[te])
    sv = np.stack(sv, axis=-1) if isinstance(sv, list) else np.asarray(sv)
    if sv.ndim == 2:
        sv = sv[:, :, None]
    mabs = np.abs(sv).mean(axis=0)

    say()
    say("  top DCT features by mean |SHAP|:")
    topk_table(mabs, names, classes, k=15)
    say()
    say("  reminder: index k means k/2 cycles per leaf height, so halve any")
    say("  rowper_/colper_/peak_ number to read it as a count of lines.")

    os.makedirs(OUTDIR, exist_ok=True)
    for ci, cname in enumerate(classes):
        plt.figure()
        shap.summary_plot(sv[:, :, ci], X[te], feature_names=names,
                          max_display=15, show=False)
        plt.title("DCT features - %s" % cname)
        plt.tight_layout()
        p = os.path.join(OUTDIR, "dct_shap_%s.png" % cname)
        plt.savefig(p, dpi=150)
        plt.close()
        say("  wrote %s" % p)

    plt.figure(figsize=(8, 6))
    k = 20
    idx = np.argsort(-mabs.mean(axis=1))[:k][::-1]
    bottom = np.zeros(k)
    for ci, cname in enumerate(classes):
        plt.barh([names[i] for i in idx], mabs[idx, ci], left=bottom,
                 label=cname)
        bottom = bottom + mabs[idx, ci]
    plt.xlabel("mean |SHAP| (stacked over classes)")
    plt.title("DCT features - attribution by class")
    plt.legend()
    plt.tight_layout()
    p = os.path.join(OUTDIR, "dct_shap_bar.png")
    plt.savefig(p, dpi=150)
    plt.close()
    say("  wrote %s" % p)
    say("  section B done in %.1f min" % ((time.time() - t0) / 60))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["dinov2", "dct"], default=None)
    ap.add_argument("--crops", type=int, default=150,
                    help="crops explained by KernelSHAP (cost scales linearly)")
    ap.add_argument("--background", type=int, default=40)
    ap.add_argument("--exemplars", type=int, default=4)
    args = ap.parse_args()

    os.makedirs(OUTDIR, exist_ok=True)
    say("data     : %s" % pipeline.DATA)
    say("split    : seed %d, outer fold %d of 5, grouped by manuscript"
        % (SEED, FOLD))

    if args.only != "dct":
        dinov2_shap(args.crops, args.background, args.exemplars)
    if args.only != "dinov2":
        dct_shap()

    with open(REPORT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(_lines) + "\n")
    print()
    print("written %s" % REPORT)


if __name__ == "__main__":
    main()
