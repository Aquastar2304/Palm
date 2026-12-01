"""Project Palm - shared pipeline for comparing feature-extraction backbones.

Everything that must stay IDENTICAL between backbones lives here, so the only
variable in the experiment is the network that turns a tile into a vector:

    tiles      read from data/tiles_manifest.csv - the exact 58,071 tile boxes
               AlexNet saw, so no re-cropping or re-tiling ever happens
    pooling    L2-normalise each tile -> mean -> L2-normalise again
    folds      StratifiedGroupKFold(5, shuffle=True, random_state=0) grouped by
               manuscript, or LeaveOneGroupOut (159 folds)
    voting     tile -> crop -> manuscript by majority
    metric     source-level macro-F1
    models     the five that earned a LOSO run on AlexNet features

A backbone is described by a tiny spec module in backbones/<name>/spec.py.
Nothing else differs.

IMPORTANT - the measurement floor
---------------------------------
With 159 manuscripts the binomial standard error is about +/- 0.039, so a
delta smaller than 0.04 is NOT a result, whichever direction it points.  Three
representation-level changes have already been tested on AlexNet features
(PCA on/off, post-ReLU, PCA-whitening) and all three landed inside that band.
Treat a small positive delta as a tie, not a win.
"""
import csv, json, os, sys, time
from collections import Counter, OrderedDict

import numpy as np

# torch is imported at module level only so the Dataset below can subclass it.
# It is guarded so that check_setup.py can still import this module and give a
# useful report on a machine where torch is missing or broken.
try:
    import torch
    from torch.utils.data import Dataset as _TorchDataset
except Exception:                                      # pragma: no cover
    torch = None
    _TorchDataset = object

HERE = os.path.dirname(os.path.abspath(__file__))
# PALM_DATA points this at an alternative export (e.g. data_merged) without
# disturbing data/, so the original 4-class set and its caches stay valid.
DATA = os.environ.get("PALM_DATA") or os.path.join(HERE, "data")
BACKBONE_DIR = os.path.join(HERE, "backbones")

JOBS = max(1, (os.cpu_count() or 4) - 2)
WORKERS = min(6, max(0, (os.cpu_count() or 4) - 2))
FOLDS = 5
NDIM = 256                      # PCA target, matching the AlexNet experiments


class _CropTiles(_TorchDataset):
    """All tiles of one crop, decoded and resized in a worker process.

    This class exists for one reason: speed.  Doing the JPEG decode, the
    per-tile crop and the resize inline in the main process tops out around
    130 tiles/s, which leaves the GPU idle about 93% of the time - measured,
    not guessed (AlexNet benchmarks at 1700 tiles/s on the same card).  The
    work is embarrassingly parallel, so it belongs in DataLoader workers.

    It must stay at module level: Windows spawns workers rather than forking,
    so anything a worker touches has to be importable and picklable.
    """

    def __init__(self, data_dir, crops, prep):
        self.data_dir = data_dir
        # [(relpath, [(row_index, x0, y0, x1, y1), ...])] - each crop carries
        # its own boxes, so the 58k-row manifest is never pickled out to the
        # workers.  Sending it cost seconds of spawn time on every run.
        self.crops = crops
        self.prep = prep

    def __len__(self):
        return len(self.crops)

    def __getitem__(self, i):
        from PIL import Image
        rel, boxes = self.crops[i]
        p = os.path.join(self.data_dir, rel.replace("/", os.sep))
        try:
            with Image.open(p) as im:
                leaf = im.convert("RGB")
                ts = [self.prep(leaf.crop((b[1], b[2], b[3], b[4])))
                      for b in boxes]
            rows = torch.tensor([b[0] for b in boxes], dtype=torch.long)
            return torch.stack(ts), rows, ""
        except Exception as e:
            return (torch.zeros(0), torch.zeros(0, dtype=torch.long),
                    "{}: {}".format(rel, e))


def _collate(items):
    """Keep the per-crop grouping; extract() re-batches to a fixed width."""
    return items


def _otsu01(v):
    """Otsu threshold on a float image already scaled to [0, 1]."""
    h, _ = np.histogram(v, bins=256, range=(0.0, 1.0))
    h = h.astype(np.float64)
    tot = h.sum()
    if tot <= 0:
        return 0.5
    p = h / tot
    centres = (np.arange(256) + 0.5) / 256.0
    w0 = np.cumsum(p)
    m0 = np.cumsum(p * centres)
    mt = m0[-1]
    denom = w0 * (1.0 - w0)
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (mt * w0 - m0) ** 2 / denom
    between[~np.isfinite(between)] = -1.0
    return float(centres[int(np.argmax(between))])


class LeafPreproc:
    """PIL -> PIL.  Takes the leaf away and leaves the writing.

    A palm leaf is not a clean page: it is fibrous, unevenly lit, stained
    and differently coloured in every photo session.  A frozen backbone
    describing a tile spends much of its capacity on that surface rather
    than on the script, and the surface is exactly the part that does not
    generalise.

    The background is estimated with a wide Gaussian blur and DIVIDED out
    rather than subtracted, because uneven illumination is multiplicative:
    a dark corner scales every value there, it does not offset it.  What
    is left is rescaled on robust 1st/99th percentiles so one specular
    highlight cannot set the range.

    mode "nobg"     keeps the result grey, so stroke weight and contrast
                    survive - nearer to the natural-image statistics
                    DINOv2 was actually trained on.
    mode "binarize" thresholds it with Otsu, keeping only ink/not-ink.
                    Maximally invariant to the leaf, but it discards
                    stroke weight and is far out of distribution for the
                    backbone, so it may well do worse.  That is the
                    comparison worth having.

    Module level and holding only a string, so DataLoader workers can
    pickle it under Windows spawn as well as Linux fork.
    """

    def __init__(self, mode, radius=15):
        self.mode = mode
        self.radius = radius

    def __call__(self, im):
        from PIL import Image, ImageFilter
        g = im.convert("L")
        a = np.asarray(g, dtype=np.float32)
        bg = np.asarray(g.filter(ImageFilter.GaussianBlur(self.radius)),
                        dtype=np.float32)
        v = a / (bg + 1.0)
        lo, hi = np.percentile(v, 1.0), np.percentile(v, 99.0)
        v = np.clip((v - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
        if self.mode == "binarize":
            v = (v > _otsu01(v)).astype(np.float32)
        one = Image.fromarray((v * 255.0).astype(np.uint8))
        return Image.merge("RGB", (one, one, one))


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------
def load_manifest():
    """[(relpath, x0, y0, x1, y1)] in the original row order.

    Row i here corresponds to row i of y.npy / groups.npy, which is what makes
    the labels reusable without recomputation.
    """
    out = []
    with open(os.path.join(DATA, "tiles_manifest.csv"), encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            out.append((r["path"], int(r["x0"]), int(r["y0"]),
                        int(r["x1"]), int(r["y1"])))
    return out


def load_labels():
    y = np.load(os.path.join(DATA, "y.npy")).astype(np.int64)
    g = np.load(os.path.join(DATA, "groups.npy")).astype(np.int64)
    yc = np.load(os.path.join(DATA, "ycrop.npy")).astype(np.int64)
    gc = np.load(os.path.join(DATA, "gcrop.npy")).astype(np.int64)
    with open(os.path.join(DATA, "classes.json"), encoding="utf-8") as fh:
        classes = json.load(fh)
    return y, g, yc, gc, classes


def project_groups():
    """One group id per crop, keyed on the EAP PROJECT rather than the item.

    `source` in the manifest is the manuscript id (EAP105621).  The project it
    belongs to is its prefix; the first 8 characters separate the 159
    manuscripts into 24 projects, which matches how the EAP catalogue is
    organised.  It is a heuristic on the id string, not catalogue metadata.

    This exists because grouping CV by manuscript is NOT enough.  Manuscripts
    from one project were photographed in one session, with the same lighting,
    backing cloth, camera and conservation state, and that project's class mix
    is lopsided - so a model can score well by recognising the photo session
    and applying that project's class prior, without reading anything.
    Grouping by project is the honest test.
    """
    rels = list(crop_groups(load_manifest()).keys())
    proj = [r.split("/")[2][:8] for r in rels]
    ids = {p: i for i, p in enumerate(sorted(set(proj)))}
    return np.array([ids[p] for p in proj], dtype=np.int64)


def crop_groups(manifest):
    """Tile indices grouped by crop, in first-appearance order.

    This reproduces exactly how Xcrop.npy was built for AlexNet, which is why
    the stored ycrop / gcrop can be reused and verified rather than recomputed.
    """
    order = OrderedDict()
    for i, row in enumerate(manifest):
        order.setdefault(row[0], []).append(i)
    return order


def verify_data(verbose=True):
    """Check the export is complete and self-consistent. Returns True/False."""
    ok = True

    def chk(cond, msg):
        nonlocal ok
        if verbose:
            print(("  OK   " if cond else "  FAIL ") + msg)
        ok = ok and bool(cond)

    need = ["tiles_manifest.csv", "y.npy", "groups.npy", "ycrop.npy",
            "gcrop.npy", "classes.json"]
    for f in need:
        chk(os.path.exists(os.path.join(DATA, f)), "data/" + f)
    if not ok:
        return False

    man = load_manifest()
    y, g, yc, gc, classes = load_labels()
    chk(len(man) == len(y), "manifest rows == labels  ({} vs {})".format(
        len(man), len(y)))
    chk(len(y) == len(g), "labels == groups  ({} vs {})".format(len(y), len(g)))

    byc = crop_groups(man)
    chk(len(byc) == len(yc), "distinct crops == ycrop  ({} vs {})".format(
        len(byc), len(yc)))

    # the strong check: regrouping the tiles must reproduce the stored
    # per-crop labels and manuscript ids exactly
    if len(byc) == len(yc):
        y2 = np.array([y[ix[0]] for ix in byc.values()], dtype=np.int64)
        g2 = np.array([g[ix[0]] for ix in byc.values()], dtype=np.int64)
        chk(np.array_equal(y2, yc), "regrouped crop labels match ycrop.npy")
        chk(np.array_equal(g2, gc), "regrouped crop groups match gcrop.npy")

    chk(len(classes) == 4, "4 classes: " + ", ".join(classes))

    missing = [p for p in list(byc)
               if not os.path.exists(os.path.join(DATA, p.replace("/", os.sep)))]
    chk(not missing, "all {} crop images resolve on disk{}".format(
        len(byc), "" if not missing else
        "  (missing e.g. " + missing[0] + ")"))

    chk(len(np.unique(g)) == 159, "159 manuscripts ({} found)".format(
        len(np.unique(g))))
    return ok


# --------------------------------------------------------------------------
# backbones
# --------------------------------------------------------------------------
def list_backbones():
    out = []
    if not os.path.isdir(BACKBONE_DIR):
        return out
    for n in sorted(os.listdir(BACKBONE_DIR)):
        if os.path.exists(os.path.join(BACKBONE_DIR, n, "spec.py")):
            out.append(n)
    return out


def load_spec(name):
    import importlib.util
    p = os.path.join(BACKBONE_DIR, name, "spec.py")
    if not os.path.exists(p):
        raise SystemExit("no such backbone: {}  (have: {})".format(
            name, ", ".join(list_backbones())))
    sp = importlib.util.spec_from_file_location("spec_" + name, p)
    mod = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(mod)
    mod.FOLDER = os.path.join(BACKBONE_DIR, name)
    mod.KEY = name
    return mod


def build_model(spec, device, fp16):
    """Returns (model, mean, std, img_size).

    Each backbone is given ITS OWN normalisation statistics.  Forcing ImageNet
    statistics onto CLIP or SigLIP would handicap them for no reason - the
    comparison is about the representation, not about preprocessing.
    """
    import torch

    kind = getattr(spec, "KIND", "timm")
    img = getattr(spec, "IMG", 224)

    if kind == "alexnet":
        from torchvision import models
        import torch.nn as nn
        m = models.alexnet(weights=models.AlexNet_Weights.DEFAULT)
        # classifier[:5] -> Dropout, fc6, ReLU, Dropout, fc7  (fc7 PRE-ReLU)
        m.classifier = nn.Sequential(*list(m.classifier.children())[:5])
        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]
    else:
        import timm
        kw = dict(pretrained=True, num_classes=0)
        kw.update(getattr(spec, "CREATE_KWARGS", {}) or {})
        m = timm.create_model(spec.TIMM_ID, **kw)
        cfg = timm.data.resolve_model_data_config(m)
        mean, std = list(cfg["mean"]), list(cfg["std"])
        if "input_size" in cfg and not getattr(spec, "IMG", None):
            img = cfg["input_size"][-1]

    # The model stays in fp32.  Half precision is applied per-forward with
    # torch.autocast instead of m.half(), because a hard half() cast makes
    # every reduction accumulate in fp16 - and AlexNet's fc6 (9216 -> 4096)
    # overflows that accumulator, producing inf and then NaN, even though the
    # final activations peak around 49.  That bug silently poisoned about 6%
    # of tiles here before autocast replaced the manual cast.
    m = m.eval().to(device)
    for p in m.parameters():
        p.requires_grad_(False)
    return m, mean, std, img


def forward_features(spec, model, x):
    """Turn a batch of tiles into a batch of vectors."""
    import torch

    pool = getattr(spec, "POOL", "pooled")
    if pool == "pooled" or getattr(spec, "KIND", "timm") == "alexnet":
        return model(x)

    t = model.forward_features(x)
    if t.ndim == 4:                      # conv backbone: B, C, H, W
        return t.mean(dim=(2, 3))
    npfx = int(getattr(model, "num_prefix_tokens", 1))
    patch = t[:, npfx:].mean(dim=1)
    if npfx == 0:
        # No CLS/prefix token.  SigLIP pools with an attention head instead,
        # so t[:, 0] is the TOP-LEFT PATCH, not a global descriptor - using it
        # would fill half the vector with one arbitrary corner of the tile.
        # forward_head applies the model's own pooling to the tokens we have
        # already computed; it returns exactly what model(x) returns, without
        # a second pass through the trunk.
        glob = model.forward_head(t)
    else:
        glob = t[:, 0]
    return torch.cat([glob, patch], dim=1)


# --------------------------------------------------------------------------
# extraction
# --------------------------------------------------------------------------
def extract(spec, batch=32, fp16=True, device=None, limit=None, workers=None):
    """Run every tile through the backbone. Writes <folder>/Xtiles.npy."""
    from torchvision import transforms

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda":
        fp16 = False

    man = load_manifest()
    if limit:
        man = man[:limit]
    byc = crop_groups(man)

    model, mean, std, img = build_model(spec, device, fp16)
    # Optional PIL-level step before resizing, so the backbone never sees
    # the leaf surface at all.  Applied at native tile resolution, which
    # is where the background estimate is most reliable.
    mode = getattr(spec, "PREPROC", None)
    pre = [LeafPreproc(mode)] if mode else []
    prep = transforms.Compose(pre + [
        transforms.Resize((img, img)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    print("  model  {}  ({})".format(
        getattr(spec, "TIMM_ID", "torchvision/alexnet"),
        getattr(spec, "POOL", "pooled")))
    print("  device {}   fp16 {}   input {}x{}   batch {}".format(
        device, fp16, img, img, batch))
    print("  tiles  {}  from {} crops".format(len(man), len(byc)))

    use_amp = bool(fp16 and device == "cuda")

    def run_batch(xb, amp):
        """One forward. amp=False forces full fp32."""
        with torch.no_grad():
            with torch.autocast(device_type="cuda", dtype=torch.float16,
                                enabled=amp and device == "cuda"):
                return forward_features(spec, model, xb).float()

    # one probe batch to learn the output width
    probe = torch.zeros(1, 3, img, img, device=device, dtype=torch.float32)
    dim = int(run_batch(probe, use_amp).shape[1])
    print("  dim    {}".format(dim))

    out = np.lib.format.open_memmap(
        os.path.join(spec.FOLDER, "Xtiles.npy"), mode="w+",
        dtype=np.float16, shape=(len(man), dim))

    from torch.utils.data import DataLoader

    crops = [(rel, [(i,) + tuple(man[i][1:]) for i in rows])
             for rel, rows in byc.items()]
    nw = WORKERS if workers is None else max(0, int(workers))
    loader = DataLoader(_CropTiles(DATA, crops, prep),
                        batch_size=4, shuffle=False, num_workers=nw,
                        collate_fn=_collate,
                        pin_memory=(device == "cuda"))
    print("  loader {} worker process(es)   amp {}".format(nw, use_amp))

    t0 = time.time()
    pend_x, pend_i = [], []
    npend = done = nfail = ci = nrecovered = 0
    next_report = 0

    def flush():
        """Forward whatever has accumulated, in slices of exactly `batch`."""
        nonlocal pend_x, pend_i, npend, nrecovered
        if not pend_x:
            return
        X = torch.cat(pend_x)
        I = torch.cat(pend_i).numpy()
        for s in range(0, X.shape[0], batch):
            xb = X[s:s + batch].to(device)
            v = run_batch(xb, use_amp)
            # Guard: if mixed precision produced anything non-finite, redo
            # that slice in full fp32 rather than writing poison to disk.
            if use_amp and not bool(torch.isfinite(v).all()):
                v = run_batch(xb, False)
                nrecovered += int(xb.shape[0])
            out[I[s:s + batch]] = v.cpu().numpy().astype(np.float16)
        pend_x, pend_i, npend = [], [], 0

    for items in loader:
        for t, rows, err in items:
            ci += 1
            if err:
                nfail += 1
                print("  !! " + err)
                continue
            pend_x.append(t)
            pend_i.append(rows)
            npend += int(t.shape[0])
            done += int(t.shape[0])
            if npend >= batch:
                flush()
        if ci >= next_report or ci >= len(crops):
            next_report = ci + 250
            el = time.time() - t0
            rate = done / el if el > 0 else 0
            eta = (len(man) - done) / rate / 60 if rate > 0 else 0
            print("    crop {:>5}/{}   tiles {:>6}/{}   {:>5.0f} tiles/s   "
                  "ETA {:>4.1f} min".format(min(ci, len(crops)), len(crops),
                                            done, len(man), rate, eta),
                  flush=True)
    flush()
    out.flush()
    if nfail:
        print("  !! {} crop(s) failed to load".format(nfail))
    if nrecovered:
        print("  note: {} tile(s) recomputed in fp32 after a non-finite "
              "mixed-precision result".format(nrecovered))
    secs = time.time() - t0
    print("  extracted in {:.1f} min".format(secs / 60))

    # Never hand a poisoned feature matrix downstream.  sklearn's error for
    # this is "Input X contains NaN", raised deep inside a fold, which says
    # nothing about where the problem actually came from.
    chk = np.asarray(out[:], dtype=np.float32)
    nbad = int((~np.isfinite(chk)).any(axis=1).sum())
    nzero = int((chk == 0).all(axis=1).sum())
    del chk
    if nbad:
        raise RuntimeError(
            "{} of {} tile rows are NaN or inf. Re-run with --no-fp16."
            .format(nbad, out.shape[0]))
    if nzero:
        print("  !! {} tile row(s) are all zero - these were never written"
              .format(nzero))
    print("  all {} tile rows finite".format(out.shape[0]))

    with open(os.path.join(spec.FOLDER, "meta.json"), "w",
              encoding="utf-8") as fh:
        json.dump({"backbone": spec.KEY,
                   "timm_id": getattr(spec, "TIMM_ID", "alexnet"),
                   "pool": getattr(spec, "POOL", "pooled"),
                   "dim": dim, "tiles": len(man), "img": img,
                   "device": device, "fp16": bool(fp16),
                   "extract_seconds": round(secs, 1)}, fh, indent=2)
    return dim


# --------------------------------------------------------------------------
# pooling
# --------------------------------------------------------------------------
def pool(spec, verify=True):
    """tile vectors -> crop vectors. L2 -> mean -> L2, exactly as Stage 3."""
    X = np.load(os.path.join(spec.FOLDER, "Xtiles.npy"), mmap_mode="r")
    man = load_manifest()
    y, g, yc, gc, _ = load_labels()
    byc = crop_groups(man)

    Xc = np.zeros((len(byc), X.shape[1]), dtype=np.float32)
    y2 = np.zeros(len(byc), dtype=np.int64)
    g2 = np.zeros(len(byc), dtype=np.int64)
    for j, (p, ix) in enumerate(byc.items()):
        b = np.asarray(X[ix], dtype=np.float32)
        b /= (np.linalg.norm(b, axis=1, keepdims=True) + 1e-6)
        Xc[j] = b.mean(0)
        y2[j], g2[j] = y[ix[0]], g[ix[0]]
    Xc /= (np.linalg.norm(Xc, axis=1, keepdims=True) + 1e-6)

    if verify:
        assert np.array_equal(y2, yc), "pooled labels differ from ycrop.npy"
        assert np.array_equal(g2, gc), "pooled groups differ from gcrop.npy"

    np.save(os.path.join(spec.FOLDER, "Xcrop.npy"), Xc)
    print("  pooled -> {}  (labels and groups match the stored arrays)".format(
        Xc.shape))
    return Xc


# --------------------------------------------------------------------------
# training
# --------------------------------------------------------------------------
def models_for(only=None):
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.svm import SVC

    m = [("LDA", LinearDiscriminantAnalysis()),
         ("ExtraTrees", ExtraTreesClassifier(500, n_jobs=JOBS,
                                             class_weight="balanced",
                                             random_state=0))]
    try:
        from lightgbm import LGBMClassifier
        m.append(("LightGBM", LGBMClassifier(n_estimators=400, num_leaves=63,
                                             n_jobs=JOBS, verbose=-1,
                                             class_weight="balanced",
                                             random_state=0)))
    except ImportError:
        print("  ! lightgbm not installed - skipping")
    m.append(("SVC_rbf_C10", SVC(C=10.0, kernel="rbf", gamma="scale",
                                 class_weight="balanced", probability=True,
                                 random_state=0)))
    try:
        from catboost import CatBoostClassifier
        m.append(("CatBoost", CatBoostClassifier(iterations=400, depth=6,
                                                 learning_rate=0.08, verbose=0,
                                                 thread_count=JOBS,
                                                 random_seed=0)))
    except ImportError:
        print("  ! catboost not installed - skipping")

    order = {"LDA": 0, "ExtraTrees": 1, "LightGBM": 2, "SVC_rbf_C10": 3,
             "CatBoost": 4}
    m.sort(key=lambda x: order[x[0]])
    if only:
        want = {s.strip().lower() for s in only}
        unknown = want - {x[0].lower() for x in m}
        if unknown:
            raise SystemExit("unknown model(s): " + ", ".join(sorted(unknown))
                             + "   known: " + ", ".join(x[0] for x in m))
        m = [x for x in m if x[0].lower() in want]
    return m


def baseline_table(cv):
    """AlexNet source-level macro-F1 per model, for the delta column.

    Prefers the crop-pooled pca256 row, which is the configuration this
    pipeline reproduces; falls back to any crop-pooled row of that model.
    """
    ref, fallback = {}, {}
    p = os.path.join(DATA, "baseline_alexnet.csv")
    if not os.path.exists(p):
        return ref
    with open(p, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r.get("cv") != cv or r.get("level") != "source":
                continue
            if r.get("unit") != "crop_pooled":
                continue
            try:
                f1 = float(r["macro_f1"])
            except (KeyError, ValueError, TypeError):
                continue
            if r.get("representation") == "pca256" and r.get("stage") == "3":
                ref[r["model"]] = f1
            else:
                fallback.setdefault(r["model"], f1)
    for k, v in fallback.items():
        ref.setdefault(k, v)
    return ref


def srcvote(pred, grp):
    return {s: Counter(pred[grp == s].tolist()).most_common(1)[0][0]
            for s in np.unique(grp)}


def train(spec, loso=False, only=None, reps=("full", "pca256"),
          group_by="manuscript"):
    from sklearn.base import clone
    from sklearn.decomposition import PCA
    from sklearn.model_selection import StratifiedGroupKFold, LeaveOneGroupOut
    from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                                 confusion_matrix, classification_report)

    Xc = np.load(os.path.join(spec.FOLDER, "Xcrop.npy"))
    _, _, yc, gc, classes = load_labels()

    # gc always groups by MANUSCRIPT and is what source-level voting uses.
    # cvg is what the folds are cut on, which may be coarser.
    if group_by == "project":
        cvg = project_groups()
        cv = "project5"
        splits = list(StratifiedGroupKFold(FOLDS, shuffle=True,
                                           random_state=0).split(Xc, yc, cvg))
    elif loso:
        cv = "loso159"
        splits = list(LeaveOneGroupOut().split(Xc, yc, gc))
    else:
        cv = "group5"
        splits = list(StratifiedGroupKFold(FOLDS, shuffle=True,
                                           random_state=0).split(Xc, yc, gc))

    ref = baseline_table(cv)
    res_path = os.path.join(spec.FOLDER, "results.csv")
    con_path = os.path.join(spec.FOLDER, "confusion.txt")
    rows_out = []

    hdr = ("model".ljust(14) + "repr".ljust(10) + "acc".rjust(9)
           + "macroF1".rjust(9) + "alexnet".rjust(9) + "delta".rjust(9)
           + "train".rjust(8) + "sec".rjust(8))
    print("  " + "-" * len(hdr))
    print("  " + hdr)

    for rep in reps:
        if rep == "pca256" and Xc.shape[1] <= NDIM:
            continue                      # nothing to reduce
        for name, mdl in models_for(only):
            t0 = time.time()
            cp, ct, sp, st, tra, proba, ptrue = [], [], [], [], [], [], []
            try:
                for tr, te in splits:
                    Xtr, Xte = Xc[tr], Xc[te]
                    if rep == "pca256":
                        pca = PCA(n_components=min(NDIM, len(tr) - 1,
                                                   Xc.shape[1]),
                                  svd_solver="randomized", random_state=0)
                        Xtr = pca.fit_transform(Xtr)     # train fold only
                        Xte = pca.transform(Xte)
                        Xtr = Xtr / (np.linalg.norm(Xtr, axis=1,
                                                    keepdims=True) + 1e-6)
                        Xte = Xte / (np.linalg.norm(Xte, axis=1,
                                                    keepdims=True) + 1e-6)
                    est = clone(mdl).fit(Xtr, yc[tr])
                    pr = np.asarray(est.predict(Xte)).astype(np.int64).ravel()
                    cp.append(pr)
                    ct.append(yc[te])
                    tra.append(accuracy_score(
                        yc[tr],
                        np.asarray(est.predict(Xtr)).astype(np.int64).ravel()))
                    if hasattr(est, "predict_proba"):
                        try:
                            proba.append(est.predict_proba(Xte))
                            ptrue.append(yc[te])
                        except Exception:
                            pass
                    sv = srcvote(pr, gc[te])
                    stv = {s: int(yc[te][gc[te] == s][0])
                           for s in np.unique(gc[te])}
                    sp += [sv[s] for s in sv]
                    st += [stv[s] for s in sv]
            except Exception as e:
                print("  {}{}  !! {}: {}".format(name.ljust(14), rep.ljust(10),
                                                 type(e).__name__, e))
                continue

            secs = time.time() - t0
            cp, ct = np.concatenate(cp), np.concatenate(ct)
            sp, st = np.array(sp), np.array(st)
            auc = ""
            if proba:
                try:
                    auc = "%.4f" % roc_auc_score(np.concatenate(ptrue),
                                                 np.vstack(proba),
                                                 multi_class="ovr",
                                                 average="macro")
                except Exception:
                    auc = ""
            ta = float(np.mean(tra))

            for level, pp, tt in [("crop", cp, ct), ("source", sp, st)]:
                a = accuracy_score(tt, pp)
                f = f1_score(tt, pp, average="macro")
                rows_out.append({
                    "backbone": spec.KEY, "dim": Xc.shape[1],
                    "representation": rep, "model": name, "cv": cv,
                    "level": level, "accuracy": "%.4f" % a,
                    "macro_f1": "%.4f" % f,
                    "roc_auc": auc if level == "crop" else "",
                    "train_acc": "%.4f" % ta if level == "crop" else "",
                    "seconds": "%.1f" % secs,
                })
                if level == "source":
                    base = ref.get(name)
                    ds = "%+.4f" % (f - base) if base is not None else "n/a"
                    bs = "%.4f" % base if base is not None else "n/a"
                    print("  " + name.ljust(14) + rep.ljust(10)
                          + ("%.4f" % a).rjust(9) + ("%.4f" % f).rjust(9)
                          + bs.rjust(9) + ds.rjust(9)
                          + ("%.4f" % ta).rjust(8)
                          + ("%.0f" % secs).rjust(8), flush=True)

            with open(con_path, "a", encoding="utf-8") as fh:
                fh.write("\n===== {} | {} | {} | {} (SOURCE, n={}) =====\n"
                         .format(spec.KEY, rep, name, cv, len(st)))
                fh.write(str(confusion_matrix(st, sp)) + "\n")
                fh.write(classification_report(st, sp, target_names=classes,
                                               zero_division=0))

    if rows_out:
        new = not os.path.exists(res_path)
        with open(res_path, "a", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, list(rows_out[0].keys()))
            if new:
                w.writeheader()
            w.writerows(rows_out)
    return rows_out
