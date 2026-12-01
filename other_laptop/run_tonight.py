"""Every slow experiment, in one unattended run.  Laptop or Kaggle.

    python run_tonight.py                     all stages
    python run_tonight.py --stages dinov2_336 just one
    python run_tonight.py --budget-hours 11   stop starting stages at 11h
    python run_tonight.py --no-mil            skip the attention-pooling run

List items answered, on the 3-class problem (ayurveda dropped):

  6  RESOLUTION   Tiles are cut at their native 288-353px and only then
                  downsampled to 224, so about half the photographed
                  pixels are discarded at the last step.  dinov2_336
                  feeds 336px - 576 patch tokens instead of 256 - which
                  is just under native, so every pixel read is real.

  7  MULTI-SCALE  224 and 336 concatenated.  Row-for-row aligned, so it
                  costs nothing once 6 has run.

  8  MODEL SIZE   ViT-L/14 instead of ViT-B/14 at the same 224px.  Frozen,
                  inference only - the one place capacity can go without
                  120 labels overfitting it.

  9  ATTENTION    A manuscript is a bag of ~367 tiles and only some carry
     POOLING      diagnostic content; the pipeline averages them all
                  equally.  Gated-attention MIL learns which tiles matter.
                  Scored against the SAME network with the attention
                  frozen to uniform weights, so the comparison isolates
                  attention rather than the extra classifier head.

  10 LEAF REMOVAL dinov2_nobg divides the leaf background out and keeps
                  grey; dinov2_binary additionally thresholds with Otsu.

SAFE TO RERUN AND SAFE TO KILL.  Each extraction is skipped if its
Xcrop.npy exists, each stage is wrapped so one failure cannot take down
the rest, and the evaluation runs after EVERY stage - so a run stopped
part way still leaves a usable answer for whatever finished.

TIMING, GTX 1650 (measured 7.1 tiles/s for ViT-B at 224):
    dinov2_336    ~3.1 tiles/s  ~5.2 h      dinov2_large  ~2.4  ~6.7 h
    dinov2_nobg   ~5.5 tiles/s  ~2.9 h      dinov2_binary ~5.5  ~2.9 h
On a Kaggle T4 expect roughly 1.2-2 h each, JPEG decoding being the
limit rather than the GPU.  Use --budget-hours 11 to respect the 12 h
session cap.
"""
import os
import sys
import time
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
warnings.filterwarnings("ignore")

LOG = os.path.join(HERE, "results", "tonight.log")
ALL_STAGES = ["dinov2_336", "dinov2_large", "dinov2_nobg", "dinov2_binary"]
DROP = "ayurveda"
SEED = 0
T0 = time.time()
_fh = None


def say(*a):
    global _fh
    msg = " ".join(str(x) for x in a)
    line = "[{}] {}".format(time.strftime("%H:%M:%S"), msg) if msg else ""
    print(line, flush=True)
    if _fh is None:
        os.makedirs(os.path.dirname(LOG), exist_ok=True)
        _fh = open(LOG, "a", encoding="utf-8")
    _fh.write(line + "\n")
    _fh.flush()


def hours():
    return (time.time() - T0) / 3600.0


def xcrop(n):
    return os.path.join(HERE, "backbones", n, "Xcrop.npy")


def xtiles(n):
    return os.path.join(HERE, "backbones", n, "Xtiles.npy")


def l2(A):
    return A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-6)


# ----------------------------------------------------------- extraction
def extract_stage(name):
    import pipeline
    if os.path.exists(xcrop(name)):
        say("  {} already extracted - skipping".format(name))
        return
    say("  {} extracting".format(name))
    t = time.time()
    try:
        sp = pipeline.load_spec(name)
        pipeline.extract(sp, batch=16)
        pipeline.pool(sp)
        say("  {} done in {:.2f} h".format(name, (time.time() - t) / 3600))
    except Exception as e:
        say("  {} FAILED {}: {}".format(name, type(e).__name__, e))


# ------------------------------------------------------------- 3 classes
def load3():
    import pipeline
    y, g, yc, gc, classes = pipeline.load_labels()
    d = classes.index(DROP)
    keepc = [c for c in range(len(classes)) if c != d]
    rm = {c: i for i, c in enumerate(keepc)}
    names = [classes[c] for c in keepc]
    kc = yc != d
    kt = y != d
    return (kc, np.array([rm[v] for v in yc[kc]]), gc[kc],
            kt, np.array([rm[v] for v in y[kt]]), g[kt], names)


# ------------------------------------------------- nested CV (items 6-8,10)
def nested_svc(X, y, g, splits):
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import Normalizer
    from sklearn.decomposition import PCA
    from sklearn.svm import SVC
    from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
    from sklearn.metrics import f1_score

    pipe = Pipeline([("pca", PCA(svd_solver="randomized",
                                 random_state=SEED)),
                     ("l2", Normalizer()),
                     ("clf", SVC(kernel="rbf", probability=True,
                                 random_state=SEED))])
    grid = {"pca__n_components": [64, 128, 256],
            "clf__C": [1, 10, 100],
            "clf__gamma": ["scale", 0.01, 0.1, 0.3]}
    prob = np.zeros((len(y), 3))
    picks = []
    for tr, te in splits:
        gs = GridSearchCV(pipe, grid, scoring="f1_macro", n_jobs=-1,
                          cv=StratifiedGroupKFold(3, shuffle=True,
                                                  random_state=SEED))
        gs.fit(X[tr], y[tr], groups=g[tr])
        prob[te] = gs.best_estimator_.predict_proba(X[te])
        picks.append({k.split("__")[-1]: v
                      for k, v in gs.best_params_.items()})
    srcs = np.unique(g)
    yt = np.array([y[g == s][0] for s in srcs])
    pv = np.array([prob[g == s].mean(0).argmax() for s in srcs])
    return f1_score(yt, pv, average="macro"), yt, pv, picks


# ------------------------------------------------ attention MIL (item 9)
def mil(backbone, kt, yt_tile, gt_tile, names, dim=128, epochs=60):
    """Gated-attention pooling over a manuscript's tiles.

    Compared against the identical network with attention replaced by
    uniform weights, so what is measured is attention itself and not the
    extra non-linear head that comes with it.
    """
    import torch
    import torch.nn as nn
    from sklearn.decomposition import PCA
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.metrics import f1_score

    p = xtiles(backbone)
    if not os.path.exists(p):
        say("  MIL: {} has no Xtiles.npy - skipping".format(backbone))
        return
    X = np.asarray(np.load(p, mmap_mode="r")[kt], dtype=np.float32)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    bags = [np.flatnonzero(gt_tile == s) for s in np.unique(gt_tile)]
    ybag = np.array([yt_tile[b[0]] for b in bags])

    class Net(nn.Module):
        def __init__(self, d, L=64, gated=True):
            super().__init__()
            self.gated = gated
            self.fc = nn.Sequential(nn.Linear(d, L), nn.ReLU(),
                                    nn.Dropout(0.3))
            self.V = nn.Linear(L, 32)
            self.U = nn.Linear(L, 32)
            self.w = nn.Linear(32, 1)
            self.out = nn.Linear(L, 3)

        def forward(self, x):
            h = self.fc(x)
            if self.gated:
                a = self.w(torch.tanh(self.V(h)) * torch.sigmoid(self.U(h)))
                a = torch.softmax(a, dim=0)
            else:                       # uniform weights = plain mean
                a = torch.full((h.shape[0], 1), 1.0 / h.shape[0],
                               device=h.device)
            return self.out((a * h).sum(0, keepdim=True))

    res = {}
    for gated in (False, True):
        pred = np.zeros(len(bags), dtype=np.int64)
        sp = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
        for tr, te in sp.split(np.zeros(len(bags)), ybag,
                               np.arange(len(bags))):
            rows = np.concatenate([bags[i] for i in tr])
            sub = rows[::7] if len(rows) > 20000 else rows
            pca = PCA(n_components=dim, svd_solver="randomized",
                      random_state=SEED).fit(X[sub])
            torch.manual_seed(SEED)
            net = Net(dim, gated=gated).to(dev)
            opt = torch.optim.AdamW(net.parameters(), lr=1e-3,
                                    weight_decay=1e-2)
            lf = torch.nn.CrossEntropyLoss()
            Z = {i: torch.tensor(
                l2(pca.transform(X[bags[i]])), dtype=torch.float32,
                device=dev) for i in list(tr) + list(te)}
            for _ in range(epochs):
                net.train()
                for i in np.random.permutation(tr):
                    opt.zero_grad(set_to_none=True)
                    loss = lf(net(Z[i]),
                              torch.tensor([ybag[i]], device=dev))
                    loss.backward()
                    opt.step()
            net.eval()
            with torch.no_grad():
                for i in te:
                    pred[i] = int(net(Z[i]).argmax(1).item())
        res[gated] = f1_score(ybag, pred, average="macro")
    say("  {:<38}{:>9.4f}  uniform-weight control".format(
        "MIL on {} (item 9)".format(backbone), res[False]))
    say("  {:<38}{:>9.4f}  gated attention".format("", res[True]))


# ------------------------------------------------------------ evaluation
def evaluate(kc, yc3, gc3, names, do_mil=False, mil_args=None):
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.metrics import classification_report

    def f(n):
        return (l2(np.load(xcrop(n)).astype(np.float64)[kc])
                if os.path.exists(xcrop(n)) else None)

    B, B336 = f("dinov2"), f("dinov2_336")
    L, NB, BN = f("dinov2_large"), f("dinov2_nobg"), f("dinov2_binary")

    def cat(*xs):
        return None if any(x is None for x in xs) else l2(np.hstack(xs))

    reps = [("ViT-B 224  (current best)", B),
            ("ViT-B 336  (item 6)", B336),
            ("ViT-B 224+336 multiscale (item 7)", cat(B, B336)),
            ("ViT-L 224  (item 8)", L),
            ("ViT-L + ViT-B 224", cat(B, L)),
            ("no-background grey (item 10a)", NB),
            ("Otsu binarised (item 10b)", BN),
            ("raw + no-background", cat(B, NB))]
    anchor = next((x for _, x in reps if x is not None), None)
    if anchor is None:
        say("  no features at all - nothing to evaluate")
        return
    splits = list(StratifiedGroupKFold(
        5, shuffle=True, random_state=SEED).split(anchor, yc3, gc3))

    say("")
    say("EVALUATION  3 classes {}  {} manuscripts  chance 0.3333  "
        "1 SE +/-0.040".format(names, len(np.unique(gc3))))
    say("  {:<38}{:>9}  {}".format("representation", "nestedF1", "detail"))
    say("  " + "-" * 78)
    best = (None, -1.0, None, None)
    for label, X in reps:
        if X is None:
            say("  {:<38}{:>9}  (not built)".format(label, "-"))
            continue
        t = time.time()
        try:
            s, yt, pv, picks = nested_svc(X, yc3, gc3, splits)
        except Exception as e:
            say("  {:<38}  FAILED {}: {}".format(label, type(e).__name__, e))
            continue
        if s > best[1]:
            best = (label, s, yt, pv)
        say("  {:<38}{:>9.4f}  {}d {:.1f}min fold1={}".format(
            label, s, X.shape[1], (time.time() - t) / 60, picks[0]))
    if do_mil and mil_args is not None:
        try:
            mil(*mil_args)
        except Exception as e:
            say("  MIL FAILED {}: {}".format(type(e).__name__, e))
    if best[0] is not None:
        say("")
        say("BEST: {} -> {:.4f}   (previous headline 0.7410)".format(
            best[0], best[1]))
        for line in classification_report(best[2], best[3],
                                          target_names=names,
                                          digits=3).split("\n"):
            say("  " + line)


def main():
    av = sys.argv[1:]

    def opt(flag, default):
        return av[av.index(flag) + 1] if flag in av else default

    stages = [s for s in opt("--stages", ",".join(ALL_STAGES)).split(",")
              if s]
    budget = float(opt("--budget-hours", "99"))
    do_mil = "--no-mil" not in av

    kc, yc3, gc3, kt, yt3, gt3, names = load3()
    say("=" * 78)
    say("run_tonight.py   stages: {}   budget {} h   mil {}".format(
        ", ".join(stages) or "(none)", budget, do_mil))
    say("  {} manuscripts, {} crops, {} tiles, classes {}".format(
        len(np.unique(gc3)), len(yc3), len(yt3), names))
    say("=" * 78)

    # MIL first: it needs no extraction, so an answer to item 9 exists
    # within minutes even if every extraction later fails.
    evaluate(kc, yc3, gc3, names, do_mil=do_mil,
             mil_args=("dinov2", kt, yt3, gt3, names))

    for name in stages:
        if hours() > budget:
            say("  budget {} h reached - not starting {}".format(budget,
                                                                 name))
            continue
        extract_stage(name)
        try:
            evaluate(kc, yc3, gc3, names)
        except Exception as e:
            say("EVALUATION FAILED {}: {}".format(type(e).__name__, e))

    say("")
    say("ALL DONE in {:.2f} h   log: {}".format(hours(), LOG))


if __name__ == "__main__":
    main()
