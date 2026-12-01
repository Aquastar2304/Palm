"""Fine-tune a CNN end to end, instead of freezing someone else's features.

    python finetune.py                    5-fold, folds cut on manuscript
    python finetune.py --group-by project folds cut on EAP project
    python finetune.py --epochs 1 --folds 1 --limit 6000     smoke test
    python finetune.py --no-gray --freeze ''                 ablations

WHY

Every number in this project so far comes from a shallow classifier sitting on
top of a network that has never seen a palm leaf.  Swapping which frozen
network barely moved anything, which is itself the evidence that the freezing
is the constraint rather than the choice of backbone.  Fine-tuning lets the
filters adapt to this script, this ink and this leaf surface.

WHAT IT DOES NOT FIX

It will not fix the archive confound.  A fine-tuned network is if anything
BETTER at spotting which photo session an image came from, so a big jump under
group5 means little on its own.  That is why this script runs under both fold
schemes and reports both.  The project5 number is the one that matters.

THE TILE CACHE

A crop is a 3150 x 351 JPEG holding about 16 tiles.  Reading one tile at a
time means decoding that whole JPEG 16 times per epoch, which measured at 40
tiles/s - nineteen minutes an epoch, eight hours for the run.  So every tile
is decoded ONCE into a 224x224 uint8 cache (about 8.7 GB) and every epoch
after that reads straight from it.  The cache is built once and reused by both
fold schemes.  Delete tiles_u8.npy to force a rebuild.

PROTOCOL

Identical to the frozen pipeline so the numbers are comparable: the same
StratifiedGroupKFold(5, seed 0), tile predictions voted to crop level and then
to manuscript level, macro-F1 over 159 manuscripts.  Tiles never cross the
split, because the folds are cut on whole manuscripts (or whole projects).
"""
import argparse, csv, json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

FOLDER = os.path.join(HERE, "backbones", "finetune_r18")
CACHE = os.path.join(FOLDER, "tiles_u8.npy")
# Written only after the last tile lands.  The .npy is allocated at full
# size the instant it is created, so its existence and shape prove nothing
# about how much of it is filled - an interrupted build leaves a correctly
# shaped file full of zeros, which would train silently on black tiles.
DONE = os.path.join(FOLDER, "tiles_u8.done")
TILE_PX = 224
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
# ImageNet statistics collapsed to luminance, for the grayscale path.
GRAY_MEAN = [0.449, 0.449, 0.449]
GRAY_STD = [0.226, 0.226, 0.226]


# --------------------------------------------------------------- tile cache
def _decode_crop(job):
    """Decode one crop and return all of its tiles as 224x224 uint8."""
    from PIL import Image
    import pipeline
    rel, boxes = job
    p = os.path.join(pipeline.DATA, rel.replace("/", os.sep))
    out = []
    try:
        with Image.open(p) as im:
            leaf = im.convert("RGB")
            for row, x0, y0, x1, y1 in boxes:
                t = leaf.crop((x0, y0, x1, y1)).resize(
                    (TILE_PX, TILE_PX), Image.BILINEAR)
                out.append((row, np.asarray(t, dtype=np.uint8)))
    except Exception as e:
        return [], "{}: {}".format(rel, e)
    return out, ""


def build_cache(say=print, workers=None):
    import pipeline
    man = pipeline.load_manifest()
    n = len(man)
    if os.path.exists(CACHE):
        try:
            mm = np.load(CACHE, mmap_mode="r")
            if mm.shape != (n, TILE_PX, TILE_PX, 3):
                say("  cache has wrong shape {} - rebuilding".format(mm.shape))
            elif not os.path.exists(DONE):
                say("  cache exists but was never finished - rebuilding")
            else:
                say("  tile cache already built: {}".format(mm.shape))
                return CACHE
            del mm
        except Exception:
            say("  cache unreadable - rebuilding")

    need = n * TILE_PX * TILE_PX * 3 / 1024 ** 3
    import shutil
    free = shutil.disk_usage(HERE).free / 1024 ** 3
    say("  building tile cache: {} tiles, {:.1f} GB needed, {:.1f} GB free"
        .format(n, need, free))
    if free < need + 2:
        raise RuntimeError(
            "need {:.1f} GB for the tile cache but only {:.1f} GB is free"
            .format(need, free))

    jobs = {}
    for i, (rel, x0, y0, x1, y1) in enumerate(man):
        jobs.setdefault(rel, []).append((i, x0, y0, x1, y1))
    jobs = list(jobs.items())

    if workers is None:
        workers = min(6, max(1, (os.cpu_count() or 4) - 2))
    os.makedirs(FOLDER, exist_ok=True)
    mm = np.lib.format.open_memmap(
        CACHE, mode="w+", dtype=np.uint8, shape=(n, TILE_PX, TILE_PX, 3))

    t0, done, bad = time.time(), 0, []
    import multiprocessing as mp
    with mp.Pool(workers) as pool:
        for k, (tiles, err) in enumerate(
                pool.imap(_decode_crop, jobs, chunksize=8), 1):
            if err:
                bad.append(err)
            for row, arr in tiles:
                mm[row] = arr
                done += 1
            if k % 400 == 0 or k == len(jobs):
                el = time.time() - t0
                say("    {:>5}/{} crops   {} tiles   {:.0f} tiles/s   "
                    "{:.1f} min".format(k, len(jobs), done,
                                        done / max(el, 1e-9), el / 60))
    mm.flush()
    del mm
    if bad:
        say("  !! {} crop(s) failed, their tiles are blank:".format(len(bad)))
        for e in bad[:3]:
            say("     " + e[-70:])
    with open(DONE, "w", encoding="utf-8") as fh:
        print("{} tiles  {}px  {}".format(
            n, TILE_PX, time.strftime("%Y-%m-%d %H:%M:%S")), file=fh)
    say("  tile cache written in {:.1f} min".format((time.time() - t0) / 60))
    return CACHE


# ------------------------------------------------------------------ dataset
class TileSet:
    """Reads 224x224 uint8 tiles from the memmap cache.

    Module level, and the memmap is opened lazily inside each worker: Windows
    spawns DataLoader workers rather than forking, so an open memmap handle
    cannot be inherited.
    """

    def __init__(self, cache_path, idx, labels, train, gray=True):
        from torchvision import transforms as T
        self.path = cache_path
        self.idx = np.asarray(idx)
        self.lab = np.asarray(labels)
        self.mm = None

        # Grayscale here is DE-CONFOUNDING, not cosmetic.  What separates
        # one EAP photo session from another is largely colour: white
        # balance, the backing cloth, how yellow the leaf reads under that
        # lamp.  What separates the four domains is script and layout,
        # which survive grayscale untouched.  So this removes far more
        # confound than signal.  Three identical channels are kept so the
        # ImageNet-pretrained conv1 still applies unchanged.
        pre = [T.Grayscale(num_output_channels=3)] if gray else []
        # Deterministic per-tile autocontrast, on TRAIN AND TEST alike, so
        # absolute exposure carries no session information either.
        pre = pre + [T.RandomAutocontrast(p=1.0)]
        norm = [T.ToTensor(),
                T.Normalize(GRAY_MEAN if gray else MEAN,
                            GRAY_STD if gray else STD)]

        if train:
            # No horizontal flip: mirroring a script is not something any real
            # manuscript undergoes, and it would teach the net that reversed
            # Tamil is the same thing as Tamil.
            aug = [
                T.RandomResizedCrop(TILE_PX, scale=(0.6, 1.0),
                                    ratio=(0.8, 1.25)),
                T.RandomRotation(5, fill=(128, 128, 128)),
                # Heavy on brightness and contrast because those ARE the
                # session's signature; under gray there is no saturation
                # or hue left for them to move.
                (T.ColorJitter(brightness=0.6, contrast=0.6) if gray
                 else T.ColorJitter(0.6, 0.6, 0.4, 0.05)),
                # Sessions also differ in focus and sharpening; vary both
                # so neither can stand in for a class.
                T.RandomApply([T.GaussianBlur(5, sigma=(0.1, 2.0))], p=0.3),
                T.RandomAdjustSharpness(2.0, p=0.3),
            ]
            self.tf = T.Compose(pre + aug + norm)
        else:
            self.tf = T.Compose(pre + norm)

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        from PIL import Image
        if self.mm is None:
            self.mm = np.load(self.path, mmap_mode="r")
        a = np.asarray(self.mm[self.idx[i]])
        return self.tf(Image.fromarray(a)), int(self.lab[i]), i


class RawTileSet:
    """The same tiles, un-augmented, for the GPU-side pipeline.

    Does nothing but copy 224x224x3 uint8 out of the memmap.  That is
    deliberate: on a 2-vCPU host anything heavier here starves the GPU,
    so every transform moves to gpuaug.GpuAug and the workers are reduced
    to a memory copy.  150 KB per tile is about 60 MB/s over PCIe at 400
    tiles/s, which is nothing.
    """

    def __init__(self, cache_path, idx, labels):
        self.path = cache_path
        self.idx = np.asarray(idx)
        self.lab = np.asarray(labels)
        self.mm = None

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        import torch
        if self.mm is None:
            self.mm = np.load(self.path, mmap_mode="r")
        # np.array, not asarray: from_numpy needs a writable buffer and a
        # memmap slice is read-only.
        a = np.array(self.mm[self.idx[i]])
        return torch.from_numpy(a), int(self.lab[i]), i


FREEZE_PARTS = {"stem": ["conv1", "bn1"], "layer1": ["layer1"],
                "layer2": ["layer2"], "layer3": ["layer3"],
                "layer4": ["layer4"]}


def build_model(n_classes, device, freeze="stem,layer1"):
    """ResNet-18 with the earliest blocks held fixed.

    conv1 and layer1 are edge, stroke and texture detectors that ImageNet
    already has right, and 3368 crops is nowhere near enough data to
    re-learn them - leaving them trainable is the shortest path to
    overfitting.  Returns the frozen modules as well, because frozen
    BatchNorm must ALSO be kept in eval mode during training:
    requires_grad=False stops the weights moving but not the running mean
    and variance, which keep drifting towards the training fold.
    """
    import torch
    from torchvision import models
    m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    m.fc = torch.nn.Linear(m.fc.in_features, n_classes)

    names = []
    for part in (s.strip() for s in (freeze or "").split(",")):
        if not part:
            continue
        if part not in FREEZE_PARTS:
            raise ValueError("unknown --freeze target {!r}; pick from {}"
                             .format(part, sorted(FREEZE_PARTS)))
        names += FREEZE_PARTS[part]

    frozen = []
    for n in names:
        mod = getattr(m, n)
        for p in mod.parameters():
            p.requires_grad = False
        frozen.append(mod)
    return m.to(device), frozen


# ----------------------------------------------------------------- the run
def run(epochs=5, folds=5, group_by="manuscript", batch=32, lr=1e-4,
        workers=None, limit=0, say=print, seed=0, gray=True,
        freeze="stem,layer1", aug="auto"):
    import torch
    from torch.utils.data import DataLoader
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
    from collections import Counter
    import pipeline

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    # Every batch is the same shape, so let cuDNN spend one step
    # picking the fastest convolution algorithm and reuse it.
    torch.backends.cudnn.benchmark = True
    build_cache(say=say, workers=workers)

    man = pipeline.load_manifest()
    y, g, yc, gc, classes = pipeline.load_labels()
    tile_crop = np.array([r[0] for r in man])
    tile_ms = g.astype(np.int64)

    if group_by == "project":
        pg = pipeline.project_groups()
        rel2p = dict(zip(pipeline.crop_groups(man).keys(), pg.tolist()))
        cvg = np.array([rel2p[r] for r in tile_crop], dtype=np.int64)
        cv = "project5"
    else:
        cvg = tile_ms
        cv = "group5"

    sel = np.arange(len(man))
    if limit and limit < len(man):
        # a RANDOM subset, not the head: the manifest is ordered by class, so
        # the first N tiles are all one class and a smoke test on them is
        # meaningless
        sel = np.sort(np.random.default_rng(seed).choice(
            len(man), size=limit, replace=False))
        say("  LIMIT {} tiles sampled at random - SMOKE TEST, not a result"
            .format(limit))

    yt = y[sel].astype(np.int64)
    gsel, mssel, cropsel = cvg[sel], tile_ms[sel], tile_crop[sel]

    # Where the augmentation runs.  'auto' puts it on the GPU whenever
    # there is a GPU and four cores or fewer to feed it: that is the Colab
    # T4 / 2-vCPU case, where the CPU path measures ~65 tiles/s against a
    # GPU wanting 350+.  With plenty of cores the CPU path is kept, since
    # it is the one every earlier result was produced with.
    ncpu = os.cpu_count() or 4
    if aug == "auto":
        aug = "gpu" if (dev == "cuda" and ncpu <= 4) else "cpu"
    on_gpu = (aug == "gpu")
    if on_gpu and dev != "cuda":
        say("  --aug gpu asked for but no CUDA device; falling back to cpu")
        on_gpu = False

    if workers is None:
        if on_gpu:
            # The workers only copy bytes now, so one per core is right and
            # the old 'cores - 2' rule would have given 0 on a 2-vCPU box.
            workers = min(4, max(0, ncpu - 1))
        else:
            workers = min(6, max(0, ncpu - 2))

    gpu_tr = gpu_te = None
    if on_gpu:
        import gpuaug
        gm = GRAY_MEAN if gray else MEAN
        gs = GRAY_STD if gray else STD
        gpu_tr = gpuaug.GpuAug(True, gm, gs, TILE_PX, gray=gray, device=dev)
        gpu_te = gpuaug.GpuAug(False, gm, gs, TILE_PX, gray=gray, device=dev)

    say("  device {}   {} tiles   {} classes   cv {}".format(
        dev, len(sel), len(classes), cv))
    say("  augmentation on {}   {} cpu core(s), {} loader worker(s)".format(
        "GPU (batched, per-sample params)" if on_gpu else "CPU (PIL)",
        ncpu, workers))
    say("  resnet18 fine-tuned end to end   {} epoch(s), {} fold(s), "
        "batch {}, lr {}".format(epochs, folds, batch, lr))
    say("  input  {}".format(
        "GRAYSCALE + autocontrast (colour cue stripped)" if gray
        else "RGB + autocontrast"))
    say("  augment heavy photometric: brightness/contrast 0.6, "
        "blur p=0.3, sharpness p=0.3")
    say("  frozen [{}]".format(freeze or "nothing"))

    splits = list(StratifiedGroupKFold(
        5, shuffle=True, random_state=0).split(yt, yt, gsel))[:folds]

    all_pred = np.full(len(sel), -1, dtype=np.int64)
    t_start = time.time()

    for fi, (tr, te) in enumerate(splits, 1):
        say("  --- fold {}/{}   train {} tiles   test {} tiles".format(
            fi, len(splits), len(tr), len(te)))
        if on_gpu:
            dtr = RawTileSet(CACHE, sel[tr], yt[tr])
            dte = RawTileSet(CACHE, sel[te], yt[te])
        else:
            dtr = TileSet(CACHE, sel[tr], yt[tr], True, gray=gray)
            dte = TileSet(CACHE, sel[te], yt[te], False, gray=gray)
        ltr = DataLoader(dtr,
                         batch_size=batch, shuffle=True, num_workers=workers,
                         pin_memory=(dev == "cuda"), drop_last=True,
                         persistent_workers=workers > 0)
        lte = DataLoader(dte,
                         batch_size=batch * 2, shuffle=False,
                         num_workers=workers, pin_memory=(dev == "cuda"))

        model, frozen = build_model(len(classes), dev, freeze=freeze)
        cnt = Counter(yt[tr].tolist())
        # clamped: if a fold happens to be missing a class entirely, the naive
        # inverse-frequency weight explodes to thousands and the loss with it
        raw = [len(tr) / (len(classes) * cnt[c]) if cnt.get(c) else 1.0
               for c in range(len(classes))]
        wts = torch.tensor([float(min(max(w, 0.25), 4.0)) for w in raw],
                           dtype=torch.float32, device=dev)
        lossfn = torch.nn.CrossEntropyLoss(weight=wts, label_smoothing=0.05)
        train_p = [p for p in model.parameters() if p.requires_grad]
        if fi == 1:
            say("      {:,} of {:,} parameters trainable".format(
                sum(p.numel() for p in train_p),
                sum(p.numel() for p in model.parameters())))
        opt = torch.optim.AdamW(train_p, lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=lr * 10, total_steps=max(1, epochs * len(ltr)))

        for ep in range(1, epochs + 1):
            model.train()
            for mod in frozen:   # frozen BatchNorm keeps its ImageNet stats
                mod.eval()
            t0, seen, correct, tot = time.time(), 0, 0, 0.0
            for xb, yb, _ in ltr:
                xb = xb.to(dev, non_blocking=True)
                yb = yb.to(dev, non_blocking=True)
                if gpu_tr is not None:
                    xb = gpu_tr(xb)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=dev, dtype=torch.float16,
                                    enabled=(dev == "cuda")):
                    out = model(xb)
                    loss = lossfn(out, yb)
                loss.backward()
                opt.step()
                sched.step()
                seen += int(yb.numel())
                correct += int((out.argmax(1) == yb).sum())
                tot += float(loss.detach()) * int(yb.numel())
            el = time.time() - t0
            say("      epoch {}/{}  loss {:.4f}  tile-acc {:.4f}  "
                "{:.0f} tiles/s  {:.1f} min".format(
                    ep, epochs, tot / max(seen, 1), correct / max(seen, 1),
                    seen / max(el, 1e-9), el / 60))

        model.eval()
        with torch.no_grad():
            for xb, _, idx in lte:
                xb = xb.to(dev, non_blocking=True)
                if gpu_te is not None:
                    xb = gpu_te(xb)
                with torch.autocast(device_type=dev, dtype=torch.float16,
                                    enabled=(dev == "cuda")):
                    out = model(xb)
                all_pred[te[idx.numpy()]] = out.float().argmax(1).cpu().numpy()
        del model
        if dev == "cuda":
            torch.cuda.empty_cache()

    done = all_pred >= 0
    say("  {} of {} tiles predicted".format(int(done.sum()), len(sel)))

    # tile -> crop -> manuscript, exactly as the frozen pipeline votes
    crop_pred, crop_true, crop_ms = {}, {}, {}
    for i in np.flatnonzero(done):
        crop_pred.setdefault(cropsel[i], []).append(int(all_pred[i]))
        crop_true[cropsel[i]] = int(yt[i])
        crop_ms[cropsel[i]] = int(mssel[i])
    cp = {c: Counter(v).most_common(1)[0][0] for c, v in crop_pred.items()}

    ms_pred, ms_true = {}, {}
    for c, p in cp.items():
        ms_pred.setdefault(crop_ms[c], []).append(p)
        ms_true[crop_ms[c]] = crop_true[c]
    keys = sorted(ms_pred)
    sp = [Counter(ms_pred[k]).most_common(1)[0][0] for k in keys]
    st = [ms_true[k] for k in keys]

    ct = [crop_true[c] for c in cp]
    ca = accuracy_score(ct, list(cp.values()))
    cf = f1_score(ct, list(cp.values()), average="macro")
    sa, sf = accuracy_score(st, sp), f1_score(st, sp, average="macro")
    secs = time.time() - t_start

    say("")
    say("  {:<10}{:>10}{:>10}".format("level", "acc", "macroF1"))
    say("  " + "-" * 30)
    say("  {:<10}{:>10.4f}{:>10.4f}   n={}".format("crop", ca, cf, len(cp)))
    say("  {:<10}{:>10.4f}{:>10.4f}   n={}".format("source", sa, sf, len(st)))
    say("  total {:.1f} min".format(secs / 60))

    if limit:
        say("  (smoke test - not written to results.csv)")
        return []

    out = []
    for level, a, f in [("crop", ca, cf), ("source", sa, sf)]:
        out.append({"backbone": "finetune_r18", "dim": 0,
                    "representation": "e2e-gray" if gray else "e2e-rgb",
                    "model": "ResNet18-ft",
                    "cv": cv, "level": level, "accuracy": "%.4f" % a,
                    "macro_f1": "%.4f" % f, "roc_auc": "",
                    "train_acc": "", "seconds": "%.1f" % secs})
    res = os.path.join(FOLDER, "results.csv")
    new = not os.path.exists(res)
    with open(res, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, list(out[0].keys()))
        if new:
            w.writeheader()
        w.writerows(out)
    with open(os.path.join(FOLDER, "confusion.txt"), "a",
              encoding="utf-8") as fh:
        fh.write("\n===== finetune_r18 | e2e | ResNet18-ft | {} (SOURCE, "
                 "n={}) =====\n".format(cv, len(st)))
        fh.write(str(confusion_matrix(st, sp)) + "\n")
    with open(os.path.join(FOLDER, "meta.json"), "w", encoding="utf-8") as fh:
        json.dump({"epochs": epochs, "folds": len(splits), "cv": cv,
                   "batch": batch, "lr": lr, "gray": gray,
                   "freeze": freeze, "aug": "gpu" if on_gpu else "cpu",
                   "built": time.strftime("%Y-%m-%d %H:%M:%S")}, fh, indent=2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--group-by", default="manuscript",
                    choices=["manuscript", "project"])
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--cache-only", action="store_true",
                    help="build the tile cache and stop")
    ap.add_argument("--no-gray", action="store_true",
                    help="keep RGB; by default tiles go to grayscale to "
                         "strip the photo-session colour cue")
    ap.add_argument("--freeze", default="stem,layer1",
                    help="blocks to hold fixed, comma separated, or '' "
                         "for none: stem,layer1,layer2,layer3,layer4")
    ap.add_argument("--aug", default="auto", choices=["auto", "gpu", "cpu"],
                    help="where augmentation runs. auto = gpu when there is "
                         "a CUDA device and <=4 cpu cores to feed it, "
                         "otherwise the original PIL path")
    a = ap.parse_args()
    if a.cache_only:
        build_cache()
        return
    run(epochs=a.epochs, folds=a.folds, group_by=a.group_by, batch=a.batch,
        lr=a.lr, workers=a.workers, limit=a.limit, gray=not a.no_gray,
        freeze=a.freeze, aug=a.aug)


if __name__ == "__main__":
    main()
