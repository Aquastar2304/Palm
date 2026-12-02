# -*- coding: utf-8 -*-
"""Real images for the research-journey deck - one leaf, followed end to end.

    python journey_figs.py

Every image here is produced by the project's own code on real data:

  hero sample  Tantra manuscript EAP1260501, page 195 - a HELD-OUT test
               manuscript (seed-0 manuscript-grouped split), whose page 195
               carries a hand-drawn circular yantra.

  j01  original archive photograph
  j02  palm_v2.find_leaf's box on that photograph
  j03  the hue/saturation mask, built from palm_v2's own constants
  j04  the crop the model actually saw (data/crops)
  j05  the crop tiled exactly as tiles_manifest.csv records it
  j06  one tile at 224 px with DINOv2's 16 x 16 patch grid
  j07  that tile's REAL 1536-d embedding, read from Xtiles.npy
  j08  that tile's DCT spectrum, computed by dct.py
  j09  the saved model's REAL probabilities for every page of the
       manuscript, and the manuscript-level vote

plus palette-matched versions of the analysis figures and a facts.json that
the deck reads, so no number in the slides is typed by hand.
"""
import os
import sys
import json
import shutil
import pickle

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
os.environ.setdefault("PALM_DATA", os.path.join(HERE, "data_merged"))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(PROJ, "scripts"))
import pipeline  # noqa: E402
import palm_v2  # noqa: E402
import report_figs as rf  # noqa: E402
import dct  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
Image.MAX_IMAGE_PIXELS = None

OUT = os.path.join(PROJ, "presentation", "journey", "assets")
PROG = os.path.join(PROJ, "presentation", "Project_Palm_Progress_Review.pptx")
MODEL = os.path.join(PROJ, "presentation", "final", "model", "palm_dinov2_svc.pkl")

HERO_CLS, HERO_SRC, HERO_PAGE = "Tantra", "EAP1260501", "- 195.jpg"
# Chosen by eye after rendering the first five tiles: x0 = 579 is the tile that
# holds the whole hexagram yantra rather than just its edge.
HERO_TILE_X0 = 579
GALLERY = [("astrology", "EAP689212", "- 12.jpg"),
           ("literature", "EAP121715", "- 115.jpg")]

RED, CREAM, DARK, AMBER, GREY = "#D91E18", "#FBF6EF", "#1E1A17", "#F2A541", "#8A817C"
CLS_COL = {"Tantra": RED, "astrology": AMBER, "literature": DARK}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11,
    "axes.edgecolor": DARK, "axes.labelcolor": DARK, "text.color": DARK,
    "xtick.color": DARK, "ytick.color": DARK,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": CREAM, "axes.facecolor": CREAM,
    "savefig.facecolor": CREAM,
})

facts = {}


def out(name):
    return os.path.join(OUT, name)


def find(cls, src, suffix, root):
    d = os.path.join(root, cls, src)
    for f in sorted(os.listdir(d)):
        if f.endswith(suffix):
            return os.path.join(d, f), f
    raise FileNotFoundError("%s/%s/*%s" % (cls, src, suffix))


def fit_w(im, w):
    if im.size[0] <= w:
        return im
    return im.resize((w, int(im.size[1] * w / im.size[0])), Image.LANCZOS)


def save_jpg(im, name, w=1800):
    fit_w(im.convert("RGB"), w).save(out(name), quality=90)


def walkthrough():
    orig_p, fname = find(HERO_CLS, HERO_SRC, HERO_PAGE,
                         os.path.join(PROJ, "New Dataset"))
    crop_p = os.path.join(HERE, "data", "crops", HERO_CLS, HERO_SRC, fname)
    rel = "crops/%s/%s/%s" % (HERO_CLS, HERO_SRC, fname)

    orig = Image.open(orig_p).convert("RGB")
    facts["hero_original_px"] = list(orig.size)
    save_jpg(orig, "j01_original.jpg")

    box, info = palm_v2.find_leaf(orig)
    facts["hero_detect"] = {"box": list(box), **info}
    det = orig.copy()
    dr = ImageDraw.Draw(det)
    dr.rectangle(box, outline=RED, width=max(6, orig.size[0] // 260))
    save_jpg(det, "j02_detect.jpg")

    H, S, V, sc = palm_v2._hsv(orig)
    hue_ok = (H >= palm_v2.HUE_LO) & (H <= palm_v2.HUE_HI) & (V >= palm_v2.LEAF_V_MIN)
    mask = hue_ok & (S >= palm_v2.LEAF_S_MIN)
    adapted = False
    if mask.mean() > palm_v2.ADAPT_COVER and hue_ok.any():
        t = max(palm_v2.LEAF_S_MIN, palm_v2._otsu(S[hue_ok]))
        if (hue_ok & (S >= t)).mean() > 0.002:
            mask, adapted = hue_ok & (S >= t), True
    m = Image.fromarray(np.where(mask, 245, 20).astype(np.uint8)).convert("RGB")
    md = ImageDraw.Draw(m)
    md.rectangle([int(v * sc) for v in box], outline=RED,
                 width=max(3, m.size[0] // 260))
    save_jpg(m, "j03_mask.jpg")
    facts["mask_rule"] = {"hue": [int(palm_v2.HUE_LO), int(palm_v2.HUE_HI)],
                          "s_min": int(palm_v2.LEAF_S_MIN),
                          "v_min": int(palm_v2.LEAF_V_MIN),
                          "otsu_resplit": adapted,
                          "coverage": round(float(mask.mean()), 3)}

    crop = Image.open(crop_p).convert("RGB")
    facts["hero_crop_px"] = list(crop.size)
    save_jpg(crop, "j04_crop.jpg", w=2400)

    man = pipeline.load_manifest()
    rows = [i for i, r in enumerate(man) if r[0] == rel]
    kept = [man[i][1:] for i in rows]
    cand = palm_v2.tile_boxes(*crop.size)
    facts["hero_tiles"] = {"candidates": len(cand), "kept": len(kept),
                           "side_px": int(min(crop.size))}
    tl = crop.copy()
    td = ImageDraw.Draw(tl)
    tw = max(5, crop.size[1] // 55)
    kept_set = {tuple(k) for k in kept}
    for k, c in enumerate(cand):
        col = (RED if k % 2 == 0 else "#FFFFFF") if tuple(c) in kept_set else GREY
        inset = tw * (k % 2)
        td.rectangle((c[0] + inset, c[1] + inset, c[2] - inset, c[3] - inset),
                     outline=col, width=tw)
    save_jpg(tl, "j05_tiles.jpg", w=2400)

    pick = [k for k in range(len(kept)) if kept[k][0] == HERO_TILE_X0][0]
    facts["hero_tile_box"] = list(kept[pick])
    tb = kept[pick]
    trow = rows[pick]
    big = crop.crop(tb).resize((224, 224), Image.BILINEAR).resize((672, 672), Image.BILINEAR)
    gd = ImageDraw.Draw(big)
    for k in range(1, 16):
        gd.line([(k * 42, 0), (k * 42, 672)], fill=(255, 255, 255), width=1)
        gd.line([(0, k * 42), (672, k * 42)], fill=(255, 255, 255), width=1)
    big.save(out("j06_tile_grid.jpg"), quality=92)
    crop.crop(tb).resize((672, 672), Image.BILINEAR).save(out("j06_tile.jpg"), quality=92)

    spec = pipeline.load_spec("dinov2_v3")
    Xt = np.load(os.path.join(spec.FOLDER, "Xtiles.npy"), mmap_mode="r")
    v = np.asarray(Xt[trow], dtype=np.float32)
    facts["hero_embedding"] = {"dim": int(v.size), "row": int(trow),
                               "norm_cls": round(float(np.linalg.norm(v[:768])), 2),
                               "norm_patch": round(float(np.linalg.norm(v[768:])), 2)}
    fig, ax = plt.subplots(2, 1, figsize=(11, 3.4))
    lim = np.percentile(np.abs(v), 99)
    for a, seg, lab in ((ax[0], v[:768], "CLS token   (768 numbers)"),
                        (ax[1], v[768:], "mean of the 256 patch tokens   (768 numbers)")):
        a.imshow(seg.reshape(12, 64), cmap="RdGy_r", vmin=-lim, vmax=lim,
                 aspect="auto", interpolation="nearest")
        a.set_xticks([])
        a.set_yticks([])
        a.set_title(lab, loc="left", fontsize=11, color=DARK)
        for s in a.spines.values():
            s.set_visible(False)
    fig.tight_layout()
    fig.savefig(out("j07_embedding.png"), dpi=170)
    plt.close(fig)

    from scipy.fft import dctn
    g = crop.crop(tb).convert("L").resize((dct.SIDE, dct.SIDE), Image.BILINEAR)
    a = np.asarray(g, dtype=np.float32)
    a = (a - a.mean()) / max(a.std(), 1e-6)
    C = dctn(a, type=2, norm="ortho")
    fv = dict(zip(dct.NAMES_TILE, dct.tile_features(g)))
    facts["hero_dct"] = {k: round(float(fv[k]), 4) for k in
                         ("peak_row_u", "peak_col_v", "aniso_row_col",
                          "diag_0_8", "diag_8_16", "colper_8_16", "rowper_16_32")}
    fig, ax = plt.subplots(figsize=(5.6, 5))
    ax.imshow(np.log1p(np.abs(C[:64, :64])), cmap="Reds", origin="upper",
              interpolation="nearest")
    ax.set_xlabel("v  -  variation ACROSS the leaf  (ruling)")
    ax.set_ylabel("u  -  variation DOWN the leaf  (text lines)")
    ax.set_title("log |DCT| of this tile, 64 x 64 lowest frequencies", fontsize=11)
    fig.tight_layout()
    fig.savefig(out("j08_dct.png"), dpi=170)
    plt.close(fig)

    blob = pickle.load(open(MODEL, "rb"))
    Xc = rf.l2(np.load(os.path.join(spec.FOLDER, "Xcrop.npy")).astype(np.float64))
    y, gg, yc, gc, classes = pipeline.load_labels()
    paths = list(pipeline.crop_groups(man).keys())
    idx = [k for k, p in enumerate(paths)
           if p.startswith("crops/%s/%s/" % (HERO_CLS, HERO_SRC))]
    tr, va, te = rf.three_way(Xc, yc, gc)
    assert set(idx) <= set(te.tolist()), "hero manuscript is not in the test split"
    P = blob["pipeline"].predict_proba(Xc[idx])
    mean = P.mean(0)
    hc = classes.index(HERO_CLS)
    facts["hero_prediction"] = {
        "pages": len(idx),
        "mean_prob": {c: round(float(p), 3) for c, p in zip(classes, mean)},
        "predicted": classes[int(mean.argmax())], "true": HERO_CLS,
        "pages_argmax_correct": int((P.argmax(1) == hc).sum()),
        "in_test_split": True}
    order = np.argsort(-P[:, hc])
    fig, ax = plt.subplots(figsize=(7.4, 5.2))
    yy = np.arange(len(idx) + 2)
    left = np.zeros(len(idx))
    for ci, c in enumerate(classes):
        ax.barh(yy[2:], P[order, ci], left=left, color=CLS_COL[c], label=c,
                height=0.78, edgecolor=CREAM, linewidth=0.5)
        left += P[order, ci]
    lm = 0.0
    for ci, c in enumerate(classes):
        ax.barh([0], [mean[ci]], left=lm, color=CLS_COL[c], height=1.3,
                edgecolor=CREAM, linewidth=0.8)
        lm += mean[ci]
    ax.text(0.02, 0, "MANUSCRIPT  =  %s  %.2f" % (classes[int(mean.argmax())].upper(), mean.max()),
            va="center", color="white", fontsize=12, fontweight="bold")
    ax.set_yticks([0] + list(yy[2:]))
    ax.set_yticklabels(["mean"] + ["page %d" % (k + 1) for k in range(len(idx))], fontsize=7)
    ax.set_xlim(0, 1)
    ax.set_xlabel("class probability")
    ax.invert_yaxis()
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=3,
              fontsize=9, frameon=False)
    ax.set_title("Each page votes - the manuscript takes the mean", fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig(out("j09_prediction.png"), dpi=170)
    plt.close(fig)

    save_jpg(crop, "g_Tantra.jpg", w=2000)
    for cls, src, suf in GALLERY:
        p, _ = find(cls, src, suf, os.path.join(HERE, "data", "crops"))
        save_jpg(Image.open(p), "g_%s.jpg" % cls, w=2000)
    return classes, Xc, yc, gc, blob, tr, va, te


def analysis(classes, Xc, yc, gc, blob, tr, va, te):
    from sklearn.metrics import confusion_matrix
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.decomposition import PCA

    pipe = blob["pipeline"]
    yt, pv = rf.manuscript_level(pipe.predict_proba(Xc[te]), yc, gc, te)
    cm = confusion_matrix(yt, pv)
    facts["test_confusion"] = cm.tolist()
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.imshow(cm, cmap="Reds")
    ax.set_xticks(range(3))
    ax.set_xticklabels(classes)
    ax.set_yticks(range(3))
    ax.set_yticklabels(classes)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=16,
                    fontweight="bold",
                    color="white" if cm[i, j] > cm.max() / 2 else DARK)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    fig.savefig(out("a_confusion.png"), dpi=170)
    plt.close(fig)

    full = PCA(n_components=512, svd_solver="randomized", random_state=0).fit(Xc[tr])
    cum = 100 * np.cumsum(full.explained_variance_ratio_)
    facts["pca_cum_at"] = {str(k): round(float(cum[k - 1]), 1) for k in (50, 108, 256)}
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.fill_between(np.arange(1, 513), cum, color=RED, alpha=0.12)
    ax.plot(np.arange(1, 513), cum, color=RED, lw=2.2)
    for t, lab, ty in ((50, "90%", 34), (108, "95%", 16)):
        ax.axvline(t, color=GREY, ls="--", lw=1)
        ax.text(t + 4, ty, "%s at %d" % (lab, t), color=GREY, fontsize=10)
    ax.axvline(256, color=DARK, lw=1.4)
    ax.text(260, 55, "model keeps 256\n= %.1f%%" % cum[255], color=DARK,
            fontsize=10, fontweight="bold")
    ax.set_xlim(0, 512)
    ax.set_ylim(0, 101)
    ax.set_xlabel("principal components")
    ax.set_ylabel("cumulative variance (%)")
    fig.tight_layout()
    fig.savefig(out("a_pca.png"), dpi=170)
    plt.close(fig)

    Z = pipe.named_steps["pca"].transform(Xc)
    Zn = rf.l2(Z)
    srcs = np.unique(gc)
    Cm = np.array([Zn[gc == s].mean(0) for s in srcs])
    cy = np.array([yc[gc == s][0] for s in srcs])
    L = LinearDiscriminantAnalysis(n_components=2).fit(Z[tr], yc[tr]).transform(Cm)
    fig, ax = plt.subplots(figsize=(6.6, 4.8))
    for i, c in enumerate(classes):
        m = cy == i
        ax.scatter(L[m, 0], L[m, 1], s=26, color=CLS_COL[c], alpha=0.8,
                   edgecolor="white", linewidth=0.4, label=c)
    ax.set_xlabel("LD1")
    ax.set_ylabel("LD2")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out("a_lda.png"), dpi=170)
    plt.close(fig)

    import shap_v3
    import shap
    import lightgbm as lgb
    dspec = pipeline.load_spec("dct_v3")
    D = np.load(os.path.join(dspec.FOLDER, "Xcrop.npy")).astype(np.float64)
    names = json.load(open(os.path.join(dspec.FOLDER, "feature_names.json"),
                           encoding="utf-8"))
    ftr, fte = shap_v3.fold_split(D, yc, gc)
    mdl = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31,
                             subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
                             random_state=0, verbose=-1).fit(D[ftr], yc[ftr])
    sv = shap.TreeExplainer(mdl).shap_values(D[fte])
    sv = np.stack(sv, axis=-1) if isinstance(sv, list) else np.asarray(sv)
    mabs = np.abs(sv).mean(0)
    top = np.argsort(-mabs.mean(1))[:10][::-1]
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    yy = np.arange(len(top))
    for i, c in enumerate(classes):
        ax.barh(yy + (i - 1) * 0.27, mabs[top, i], height=0.26,
                color=CLS_COL[c], label=c)
    ax.set_yticks(yy)
    ax.set_yticklabels([names[k] for k in top], fontsize=9)
    ax.set_xlabel("mean |SHAP|")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out("a_dct_shap.png"), dpi=170)
    plt.close(fig)


def reuse_progress_images():
    """Stages that cannot be regenerated (the rejected V1 collection) or that
    already show the detector across capture setups."""
    import zipfile
    # Class of each leaf strip is taken from the picture's alt text in the
    # progress deck (strip_<class>.jpg), never from its position on the slide:
    # image-3-2 is AYURVEDA and image-3-3 is LITERATURE, and an earlier build
    # mislabelled them as astrology and Tantra.  Only image-3-4 (Tantra, the
    # hexagram) is used.
    want = {"image-4-1.jpg": "p_v1_collection.jpg",
            "image-9-1.jpg": "p_detect_setups.jpg",
            "image-9-2.jpg": "p_rejected_slip.jpg",
            "image-3-4.jpg": "p_tantra_yantra.jpg"}
    stale = out("p_astrology_grid.jpg")      # was the ayurveda strip
    if os.path.exists(stale):
        os.remove(stale)
    z = zipfile.ZipFile(PROG)
    for n in z.namelist():
        b = os.path.basename(n)
        if n.startswith("ppt/media/") and b in want:
            open(out(want[b]), "wb").write(z.read(n))
    shp = os.path.join(HERE, "results", "shap", "pc002_exemplars.jpg")
    if os.path.exists(shp):
        shutil.copy(shp, out("p_pc2_exemplars.jpg"))


def shape_facts(yc, gc, classes):
    """Does the DCT model read layout, or leaf SHAPE?  Measured, not assumed.

    Tiles are as tall as the leaf, so on a shorter leaf more tiles contain its
    vertical end-edges, which register as column periodicity.  And leaf shape
    differs by domain.  So: correlate each feature with aspect ratio, and ask
    how far aspect ratio ALONE gets under the same grouped protocol.
    """
    import warnings
    from scipy.stats import spearmanr
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.metrics import f1_score
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    warnings.filterwarnings("ignore")
    paths = list(pipeline.crop_groups(pipeline.load_manifest()).keys())
    sz = np.array([Image.open(os.path.join(pipeline.DATA, p.replace("/", os.sep))).size
                   for p in paths], float)
    ar = sz[:, 0] / sz[:, 1]
    facts["leaf_aspect_median"] = {c: round(float(np.median(ar[yc == i])), 1)
                                   for i, c in enumerate(classes)}
    dspec = pipeline.load_spec("dct_v3")
    D = np.load(os.path.join(dspec.FOLDER, "Xcrop_raw.npy"))
    names = json.load(open(os.path.join(dspec.FOLDER, "feature_names.json"), encoding="utf-8"))
    facts["aspect_spearman"] = {f: round(float(spearmanr(D[:, names.index(f)], ar).correlation), 3)
                                for f in ("colper_4_8_m", "colper_2_4_m", "colper_8_16_m",
                                          "rowper_32_64_m", "diag_0_8_s")}
    Xs = np.log(ar)[:, None]
    sc = []
    for seed in range(5):
        prob = np.zeros((len(yc), 3))
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(Xs, yc, gc):
            m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(Xs[tr], yc[tr])
            prob[te] = m.predict_proba(Xs[te])
        yt, pv = rf.manuscript_level(prob, yc, gc, np.arange(len(yc)))
        sc.append(f1_score(yt, pv, average="macro"))
    facts["shape_only_macro_f1"] = {"mean": round(float(np.mean(sc)), 3),
                                    "sd": round(float(np.std(sc)), 3)}


def main():
    os.makedirs(OUT, exist_ok=True)
    classes, Xc, yc, gc, blob, tr, va, te = walkthrough()
    analysis(classes, Xc, yc, gc, blob, tr, va, te)
    shape_facts(yc, gc, classes)
    reuse_progress_images()
    sizes = {f: list(Image.open(out(f)).size) for f in sorted(os.listdir(OUT))
             if f.lower().endswith((".png", ".jpg", ".jpeg"))}
    json.dump(sizes, open(out("sizes.json"), "w"), indent=0)
    with open(out("facts.json"), "w", encoding="utf-8") as fh:
        json.dump(facts, fh, indent=1, ensure_ascii=False)
    print(json.dumps(facts, indent=1, ensure_ascii=False))
    print("\nassets in %s" % OUT)


if __name__ == "__main__":
    main()
