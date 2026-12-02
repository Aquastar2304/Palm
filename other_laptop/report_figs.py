# -*- coding: utf-8 -*-
"""Everything the 23CSE301 rubric asks for that the project did not yet have.

    python report_figs.py

The term-project brief grades six components.  Explainability (6) was done in
shap_v3.py; problem framing, literature and preprocessing (1-3) are prose.
This script produces the three that were missing as ARTEFACTS:

  4. class separability analysis  - LDA projection, t-SNE, silhouette,
                                    Fisher ratio per class pair, confusion
  5. dimensionality analysis      - PCA scree and cumulative variance,
                                    effective dimensionality at 90/95/99%
     correlation analysis         - DCT feature correlation heatmap, and the
                                    point that PCA output is orthogonal by
                                    construction

It also satisfies two explicit instructions in the brief that the project had
never met:

  * "The trained models should be saved (Ex: pickle format) for demo"
  * "metrics for various models should present results for train / test /
     validation (as applicable)" - every earlier number in this project was
     test-only, so a real three-way manuscript-grouped split is made here.

THE SPLIT

Manuscripts, never crops, are the unit.  A manuscript's pages are far more
similar to each other than to any other manuscript's, so splitting crops would
leak and inflate every number.  60/20/20 by manuscript, stratified by class.
"""
import os
import sys
import json
import time
import pickle

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
os.environ.setdefault("PALM_DATA", os.path.join(HERE, "data_merged"))
sys.path.insert(0, HERE)
import pipeline  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

SEED = 0
OUT = os.path.join(PROJ, "presentation", "final")
FIG = os.path.join(OUT, "figures")
MET = os.path.join(OUT, "metrics")
MOD = os.path.join(OUT, "model")
BEST = {"n_components": 256, "C": 10, "gamma": 0.1}

_log = []


def say(m=""):
    print(m)
    _log.append(m)


def l2(X):
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


def three_way(X, yc, gc):
    """60/20/20 by MANUSCRIPT, stratified by class."""
    from sklearn.model_selection import StratifiedGroupKFold
    outer = list(StratifiedGroupKFold(5, shuffle=True,
                                      random_state=SEED).split(X, yc, gc))
    rest, test = outer[0]
    inner = list(StratifiedGroupKFold(4, shuffle=True, random_state=SEED).split(
        X[rest], yc[rest], gc[rest]))
    tr_i, va_i = inner[0]
    return rest[tr_i], rest[va_i], test


def manuscript_level(prob, yc, gc, idx):
    g = gc[idx]
    srcs = np.unique(g)
    yt = np.array([yc[idx][g == s][0] for s in srcs])
    pv = np.array([prob[g == s].mean(0).argmax() for s in srcs])
    return yt, pv


def score_block(name, pipe, X, yc, gc, idx, rows):
    from sklearn.metrics import accuracy_score, f1_score
    prob = pipe.predict_proba(X[idx])
    cf1 = f1_score(yc[idx], prob.argmax(1), average="macro")
    cac = accuracy_score(yc[idx], prob.argmax(1))
    yt, pv = manuscript_level(prob, yc, gc, idx)
    mf1 = f1_score(yt, pv, average="macro")
    mac = accuracy_score(yt, pv)
    rows.append((name, "crop", len(idx), cac, cf1))
    rows.append((name, "manuscript", len(yt), mac, mf1))
    say("  %-11s crops %4d  acc %.4f  macroF1 %.4f   |   manuscripts %3d  "
        "acc %.4f  macroF1 %.4f"
        % (name, len(idx), cac, cf1, len(yt), mac, mf1))
    return yt, pv


def main():
    t0 = time.time()
    for d in (FIG, MET, MOD):
        os.makedirs(d, exist_ok=True)

    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import Normalizer
    from sklearn.decomposition import PCA
    from sklearn.svm import SVC
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.manifold import TSNE
    from sklearn.metrics import (silhouette_score, confusion_matrix,
                                 classification_report)

    spec = pipeline.load_spec("dinov2_v3")
    X = l2(np.load(os.path.join(spec.FOLDER, "Xcrop.npy")).astype(np.float64))
    y, g, yc, gc, classes = pipeline.load_labels()
    say("Project Palm - report artefacts")
    say("data      : %s" % pipeline.DATA)
    say("features  : DINOv2 ViT-B/14 frozen, %s" % (X.shape,))
    say("classes   : %s" % classes)
    say("")

    tr, va, te = three_way(X, yc, gc)
    say("SPLIT (by manuscript, 60/20/20, stratified)")
    say("  train %4d crops / %3d manuscripts" % (len(tr), len(np.unique(gc[tr]))))
    say("  val   %4d crops / %3d manuscripts" % (len(va), len(np.unique(gc[va]))))
    say("  test  %4d crops / %3d manuscripts" % (len(te), len(np.unique(gc[te]))))
    ov = (set(gc[tr]) & set(gc[te])) | (set(gc[tr]) & set(gc[va])) \
        | (set(gc[va]) & set(gc[te]))
    assert not ov, "manuscript leak between splits: %s" % ov
    say("  no manuscript appears in two splits (checked)")
    say("")

    pipe = Pipeline([
        ("pca", PCA(n_components=BEST["n_components"],
                    svd_solver="randomized", random_state=SEED)),
        ("l2", Normalizer()),
        ("clf", SVC(kernel="rbf", C=BEST["C"], gamma=BEST["gamma"],
                    probability=True, random_state=SEED)),
    ])
    pipe.fit(X[tr], yc[tr])

    say("TRAIN / VALIDATION / TEST   (hyperparameters %s)" % BEST)
    rows = []
    score_block("train", pipe, X, yc, gc, tr, rows)
    score_block("validation", pipe, X, yc, gc, va, rows)
    yt, pv = score_block("test", pipe, X, yc, gc, te, rows)
    say("")

    with open(os.path.join(MET, "train_val_test.csv"), "w",
              encoding="utf-8") as fh:
        fh.write("split,level,n,accuracy,macro_f1\n")
        for r in rows:
            fh.write("%s,%s,%d,%.4f,%.4f\n" % r)

    blob = {"pipeline": pipe, "classes": classes,
            "backbone": "vit_base_patch14_dinov2.lvd142m",
            "pooling": "cls+mean", "img_size": 224,
            "hyperparameters": BEST,
            "note": "crop-level probabilities; a manuscript is the argmax of "
                    "the mean probability over its crops",
            "trained": time.strftime("%Y-%m-%d %H:%M:%S")}
    mp = os.path.join(MOD, "palm_dinov2_svc.pkl")
    with open(mp, "wb") as fh:
        pickle.dump(blob, fh, protocol=4)
    say("saved model -> %s  (%.1f MB)" % (mp, os.path.getsize(mp) / 1e6))
    say("")

    cm = confusion_matrix(yt, pv)
    say("TEST confusion (rows = true)")
    say("  " + str(cm).replace("\n", "\n  "))
    say("")
    say(classification_report(yt, pv, target_names=classes, digits=3))

    fig, ax = plt.subplots(figsize=(4.6, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=20)
    ax.set_yticks(range(len(classes)))
    ax.set_yticklabels(classes)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title("Test confusion (manuscripts)")
    fig.colorbar(im, shrink=0.8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_confusion.png"), dpi=160)
    plt.close(fig)

    full = PCA(n_components=min(512, len(tr), X.shape[1]),
               svd_solver="randomized", random_state=SEED).fit(X[tr])
    ev = full.explained_variance_ratio_
    cum = np.cumsum(ev)
    d90, d95, d99 = (int(np.searchsorted(cum, t) + 1) for t in (.90, .95, .99))
    say("DIMENSIONALITY")
    say("  1536 raw dimensions; components needed for "
        "90%% = %d, 95%% = %d, 99%% = %d of variance" % (d90, d95, d99))
    say("  the 256 components the model uses capture %.1f%%" % (100 * cum[255]))
    say("  participation ratio (effective dim) = %.1f"
        % (ev.sum() ** 2 / (ev ** 2).sum()))

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].plot(np.arange(1, 61), ev[:60], marker="o", ms=3)
    ax[0].set_xlabel("component")
    ax[0].set_ylabel("explained variance ratio")
    ax[0].set_title("Scree (first 60)")
    ax[1].plot(np.arange(1, len(cum) + 1), 100 * cum)
    for t, lab in ((d90, "90%"), (d95, "95%"), (d99, "99%")):
        ax[1].axvline(t, ls="--", lw=.8, color="grey")
        ax[1].text(t, 20, " %s @ %d" % (lab, t), rotation=90, fontsize=8)
    ax[1].axvline(256, color="crimson", lw=1)
    ax[1].text(256, 55, " model uses 256", rotation=90, fontsize=8,
               color="crimson")
    ax[1].set_xlabel("components")
    ax[1].set_ylabel("cumulative variance (%)")
    ax[1].set_title("Cumulative explained variance")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_pca_variance.png"), dpi=160)
    plt.close(fig)

    Z = pipe.named_steps["pca"].transform(X)
    Zn = l2(Z)
    sil_all = silhouette_score(Zn, yc, metric="euclidean")
    say("")
    say("CLASS SEPARABILITY")
    say("  silhouette over crops in the 256-d model space: %+.4f" % sil_all)

    srcs = np.unique(gc)
    C = np.array([Zn[gc == s].mean(0) for s in srcs])
    cy = np.array([yc[gc == s][0] for s in srcs])
    sil_ms = silhouette_score(C, cy)
    say("  silhouette over manuscript centroids:            %+.4f" % sil_ms)
    say("  (near 0 means the classes overlap heavily even where the")
    say("   classifier still separates them - a decision boundary can be")
    say("   learned without the clusters being visibly apart)")

    say("  Fisher discriminant ratio, pairwise (higher = better separated):")
    fisher = {}
    for i in range(len(classes)):
        for j in range(i + 1, len(classes)):
            a, b = C[cy == i], C[cy == j]
            num = ((a.mean(0) - b.mean(0)) ** 2).sum()
            den = a.var(0).sum() + b.var(0).sum() + 1e-12
            key = "%s vs %s" % (classes[i], classes[j])
            fisher[key] = num / den
            say("    %-24s %.3f" % (key, num / den))

    lda = LinearDiscriminantAnalysis(n_components=2).fit(Z[tr], yc[tr])
    Lc = lda.transform(C)
    ts = TSNE(n_components=2, init="pca", perplexity=30,
              random_state=SEED).fit_transform(C)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    for i, c in enumerate(classes):
        m = cy == i
        ax[0].scatter(Lc[m, 0], Lc[m, 1], s=14, alpha=.75, label=c)
        ax[1].scatter(ts[m, 0], ts[m, 1], s=14, alpha=.75, label=c)
    ax[0].set_title("LDA projection (manuscripts)")
    ax[0].set_xlabel("LD1")
    ax[0].set_ylabel("LD2")
    ax[1].set_title("t-SNE of manuscript centroids")
    ax[1].set_xticks([])
    ax[1].set_yticks([])
    for a in ax:
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_separability.png"), dpi=160)
    plt.close(fig)

    dspec = pipeline.load_spec("dct_v3")
    dxc = os.path.join(dspec.FOLDER, "Xcrop.npy")
    say("")
    say("CORRELATION")
    offZ = np.abs(np.corrcoef(Z[:, :64], rowvar=False))
    np.fill_diagonal(offZ, 0.0)
    offN = np.abs(np.corrcoef(Zn[:, :64], rowvar=False))
    np.fill_diagonal(offN, 0.0)
    say("  PCA output is uncorrelated by construction: among the first 64 raw")
    say("  components the largest |r| is %.4f." % offZ.max())
    say("  After the L2 ROW-normalisation the pipeline applies, the largest")
    say("  |r| rises to %.4f: scaling each row couples the columns, so the"
        % offN.max())
    say("  kernel does not in fact see independent axes. Measured, not assumed.")

    if os.path.exists(dxc):
        D = np.load(dxc).astype(np.float64)
        names = json.load(open(os.path.join(dspec.FOLDER,
                                            "feature_names.json"),
                               encoding="utf-8"))
        keep = np.argsort(-D.std(0))[:25]
        R = np.corrcoef(D[:, keep], rowvar=False)
        iu = np.triu_indices(len(keep), 1)
        red = float((np.abs(R)[iu] > 0.8).mean())
        med = float(np.median(np.abs(R)[iu]))
        say("  DCT features, 25 highest-variance: %.0f%% of pairs exceed"
            % (100 * red))
        say("  |r| = 0.8, median |r| = %.2f." % med)
        if red < 0.05:
            say("  They are largely NON-redundant - each band owns its own")
            say("  slice of the spectrum, so there is little for PCA to strip")
            say("  out, and every one of the 198 columns carries its own")
            say("  information. That is the opposite of the DINOv2 block.")
        else:
            say("  Substantially redundant: the 198 columns behave like far")
            say("  fewer independent measurements.")

        fig, ax = plt.subplots(figsize=(7.6, 6.4))
        im = ax.imshow(R, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(len(keep)))
        ax.set_xticklabels([names[i] for i in keep], rotation=90, fontsize=6)
        ax.set_yticks(range(len(keep)))
        ax.set_yticklabels([names[i] for i in keep], fontsize=6)
        ax.set_title("DCT feature correlation (25 highest-variance)")
        fig.colorbar(im, shrink=.8)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, "fig_correlation_dct.png"), dpi=160)
        plt.close(fig)

        oh = np.stack([(yc == i).astype(float) for i in range(len(classes))], 1)
        cc = np.zeros((D.shape[1], len(classes)))
        for k in range(D.shape[1]):
            for i in range(len(classes)):
                cc[k, i] = np.corrcoef(D[:, k], oh[:, i])[0, 1]
        best = np.argsort(-np.abs(cc).max(1))[:15][::-1]
        fig, ax = plt.subplots(figsize=(7.4, 5))
        ypos = np.arange(len(best))
        for i, c in enumerate(classes):
            ax.barh(ypos + (i - 1) * .27, cc[best, i], height=.26, label=c)
        ax.set_yticks(ypos)
        ax.set_yticklabels([names[i] for i in best], fontsize=7)
        ax.axvline(0, color="k", lw=.8)
        ax.set_xlabel("correlation with class indicator")
        ax.set_title("DCT features most correlated with class")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, "fig_correlation_class.png"), dpi=160)
        plt.close(fig)

    with open(os.path.join(MET, "analysis_report.txt"), "w",
              encoding="utf-8") as fh:
        fh.write("\n".join(_log) + "\n")
    with open(os.path.join(MET, "separability.json"), "w",
              encoding="utf-8") as fh:
        json.dump({"silhouette_crops": float(sil_all),
                   "silhouette_manuscripts": float(sil_ms),
                   "fisher_ratio": {k: float(v) for k, v in fisher.items()},
                   "pca_components_for_90pct": d90,
                   "pca_components_for_95pct": d95,
                   "pca_components_for_99pct": d99}, fh, indent=1)

    print()
    print("artefacts in %s" % OUT)
    print("done in %.1f min" % ((time.time() - t0) / 60))


if __name__ == "__main__":
    main()
