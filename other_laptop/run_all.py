"""Project Palm - run every feature extractor end to end.

    python run_all.py                     everything: extract -> pool -> train
    python run_all.py --list              show the backbones and exit
    python run_all.py --only dinov2       just one (comma-separated for several)
    python run_all.py --skip-extract      reuse features already on disk
    python run_all.py --loso              LeaveOneGroupOut instead of 5-fold
    python run_all.py --models LDA,LightGBM     restrict the classifiers
    python run_all.py --limit 2000        smoke test on the first 2000 tiles
    python run_all.py --batch 16          smaller batch if VRAM is tight
    python run_all.py --no-fp16           full precision (slower, more memory)

RECOMMENDED FIRST RUN
---------------------
    python check_setup.py                 confirm GPU, packages and data
    python run_all.py --only alexnet      the control - must reproduce ~0.54
    python run_all.py                     then the rest

AlexNet is the control, not a candidate.  Its number is already known on the
original machine (0.5407 for LDA at group5/pca256).  If it reproduces here,
the transfer was clean and every other backbone's delta is trustworthy.  If it
does NOT reproduce, stop and fix that before believing anything else.

Each backbone writes into its own folder:
    backbones/<name>/Xtiles.npy   float16 tile features
    backbones/<name>/Xcrop.npy    float32 pooled crop features
    backbones/<name>/results.csv  every run
    backbones/<name>/confusion.txt
    backbones/<name>/meta.json
and everything is collected into results/summary.csv at the end.

To bring results home you only need results/ and the per-backbone results.csv
and meta.json files.  The .npy feature files are large and regenerable; leave
them behind unless you want them.
"""
import argparse, csv, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import pipeline                                            # noqa: E402

RESULTS = os.path.join(HERE, "results")
SE = 0.039          # binomial standard error at n=159 manuscripts


def parse():
    p = argparse.ArgumentParser(add_help=True)
    p.add_argument("--list", action="store_true")
    p.add_argument("--only", default="")
    p.add_argument("--skip-extract", action="store_true")
    p.add_argument("--loso", action="store_true")
    p.add_argument("--models", default="")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--workers", type=int, default=None,
                   help="DataLoader workers for JPEG decode/resize. Default "
                        "min(6, cores-2). Use 0 to debug in-process.")
    p.add_argument("--no-fp16", action="store_true")
    p.add_argument("--reps", default="full,pca256")
    p.add_argument("--group-by", default="manuscript",
                   choices=["manuscript", "project"],
                   help="What the CV folds are cut on. 'project' holds out "
                        "whole EAP photo sessions and is the honest test.")
    return p.parse_args()


def main():
    a = parse()
    names = pipeline.list_backbones()
    if not names:
        raise SystemExit("no backbones found under " + pipeline.BACKBONE_DIR)

    if a.list:
        print("backbones available:\n")
        for n in names:
            sp = pipeline.load_spec(n)
            done = os.path.exists(os.path.join(sp.FOLDER, "Xcrop.npy"))
            print("  {:<12} {:<44} {}".format(
                n, getattr(sp, "NOTE", ""), "[features ready]" if done else ""))
        return

    if a.only:
        want = [s.strip() for s in a.only.split(",") if s.strip()]
        bad = [w for w in want if w not in names]
        if bad:
            raise SystemExit("unknown backbone(s): " + ", ".join(bad)
                             + "   have: " + ", ".join(names))
        names = want
    else:
        # control first, so a failed transfer is caught before hours of work
        names = sorted(names, key=lambda n: (n != "alexnet", n))
        # precomputed backbones (e.g. fusion) are built by run_overnight.py
        # from other backbones' features; they have no tiles of their own, so
        # they only run when asked for by name.
        names = [n for n in names
                 if getattr(pipeline.load_spec(n), "KIND", "timm")
                 != "precomputed"]

    only_models = [s for s in a.models.split(",") if s.strip()] or None
    reps = tuple(s.strip() for s in a.reps.split(",") if s.strip())

    print("=" * 78)
    print("PROJECT PALM - backbone comparison")
    print("=" * 78)
    print("backbones : " + ", ".join(names))
    if a.group_by == "project":
        cvname = "project5 (folds cut on EAP PROJECT - unseen photo sessions)"
    elif a.loso:
        cvname = "loso159 (159 folds)"
    else:
        cvname = "group5 (StratifiedGroupKFold by manuscript, seed 0)"
    print("cv        : " + cvname)
    print("reps      : " + ", ".join(reps))
    if only_models:
        print("models    : " + ", ".join(only_models))
    if a.limit:
        print("LIMIT     : first {} tiles only - SMOKE TEST, not a result"
              .format(a.limit))
    print()

    print("verifying data ...")
    if not pipeline.verify_data():
        raise SystemExit("data verification FAILED - do not trust any result")
    print()

    os.makedirs(RESULTS, exist_ok=True)
    log = open(os.path.join(RESULTS, "run_log.txt"), "a", encoding="utf-8")
    log.write("\n==== run {} ====\n".format(
        time.strftime("%Y-%m-%d %H:%M:%S")))

    t_start = time.time()
    for n in names:
        sp = pipeline.load_spec(n)
        print("=" * 78)
        print(n.upper() + "   " + getattr(sp, "NOTE", ""))
        print("=" * 78)
        t0 = time.time()
        try:
            if getattr(sp, "KIND", "timm") == "precomputed":
                xc = os.path.join(sp.FOLDER, "Xcrop.npy")
                if not os.path.exists(xc):
                    raise RuntimeError(
                        "precomputed backbone '{}' has no Xcrop.npy - build "
                        "it first with: python run_overnight.py".format(n))
                print("  precomputed crop features - no extraction needed")
            else:
                xt = os.path.join(sp.FOLDER, "Xtiles.npy")
                if a.skip_extract and os.path.exists(xt):
                    print("  reusing existing Xtiles.npy")
                else:
                    pipeline.extract(sp, batch=a.batch, fp16=not a.no_fp16,
                                     limit=a.limit or None, workers=a.workers)
                pipeline.pool(sp, verify=not a.limit)
            pipeline.train(sp, loso=a.loso, only=only_models, reps=reps,
                           group_by=a.group_by)
            msg = "{}: ok in {:.1f} min".format(n, (time.time() - t0) / 60)
        except KeyboardInterrupt:
            print("\ninterrupted - results so far are on disk")
            break
        except Exception as e:
            msg = "{}: FAILED {}: {}".format(n, type(e).__name__, e)
            print("  !! " + msg)
            import traceback
            traceback.print_exc()
        print(msg)
        log.write(msg + "\n")
        log.flush()
        print()

    summarise()
    log.close()
    print("total {:.1f} min".format((time.time() - t_start) / 60))


def summarise():
    """Collect every backbone's results.csv into results/summary.csv."""
    rows = []
    for n in pipeline.list_backbones():
        p = os.path.join(pipeline.BACKBONE_DIR, n, "results.csv")
        if not os.path.exists(p):
            continue
        with open(p, encoding="utf-8") as fh:
            rows.extend(list(csv.DictReader(fh)))
    if not rows:
        print("no results yet")
        return

    for cv in sorted({r["cv"] for r in rows}):
        ref = pipeline.baseline_table(cv)
        for r in rows:
            if r["cv"] != cv:
                continue
            b = ref.get(r["model"])
            r["alexnet_f1"] = "%.4f" % b if b is not None else ""
            r["delta"] = ("%+.4f" % (float(r["macro_f1"]) - b)
                          if b is not None and r["level"] == "source" else "")

    cols = ["backbone", "dim", "representation", "model", "cv", "level",
            "accuracy", "macro_f1", "alexnet_f1", "delta", "roc_auc",
            "train_acc", "seconds"]
    out = os.path.join(RESULTS, "summary.csv")
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    src = [r for r in rows if r["level"] == "source"]
    src.sort(key=lambda r: -float(r["macro_f1"]))
    print("=" * 78)
    print("LEADERBOARD - source-level macro-F1")
    print("=" * 78)
    print("  {:<12}{:<10}{:<14}{:<9}{:>9}{:>9}".format(
        "backbone", "repr", "model", "cv", "macroF1", "delta"))
    for r in src[:15]:
        print("  {:<12}{:<10}{:<14}{:<9}{:>9}{:>9}".format(
            r["backbone"], r["representation"], r["model"], r["cv"],
            r["macro_f1"], r.get("delta", "")))

    best = [r for r in src if r["backbone"] != "alexnet" and r.get("delta")]
    print()
    if best:
        top = max(best, key=lambda r: float(r["delta"]))
        d = float(top["delta"])
        print("  best delta vs AlexNet: {:+.4f}  ({} / {} / {})".format(
            d, top["backbone"], top["representation"], top["model"]))
        if d >= SE:
            print("  -> EXCEEDS the +/-{:.3f} standard error. Real. Worth a "
                  "LOSO run:".format(SE))
            print("     python run_all.py --loso --skip-extract --only {} "
                  "--models {}".format(top["backbone"], top["model"]))
        else:
            print("  -> INSIDE the +/-{:.3f} standard error at n=159. This is "
                  "a tie,".format(SE))
            print("     not an improvement. Do not run LOSO hoping it looks "
                  "better.")
    print()
    print("  summary written to " + out)


if __name__ == "__main__":
    main()
