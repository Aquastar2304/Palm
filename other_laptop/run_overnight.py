"""Project Palm - one unattended run that finishes the backbone comparison.

    python run_overnight.py

Start it and walk away.  Roughly 9 hours on a GTX 1650.  Every stage writes
its results to disk as it finishes, and the whole thing is RESUMABLE: if the
machine reboots or you stop it with Ctrl+C, running the same command again
skips whatever already completed and carries on from there.

WHAT IT DOES, in order (cheapest and most decisive first)

  1  alexnet        The control, re-extracted.  Its features were deleted
                    after the first control run, and `fusion` cannot include
                    the baseline block without them.  Four minutes of GPU
                    time, and it re-confirms the control on this machine.
  2  dinov2-loso    DINOv2 under leave-one-manuscript-out.  No extraction -
                    the features are already on disk.  This is the stage that
                    decides whether DINOv2's group5 lead is real, so it runs
                    first: if it collapses the way the whitening gains did,
                    you know that before the GPU spends eight hours.
  3  convnextv2     A MODERN CNN.  The most informative of the three, because
                    it separates "newer architecture" from "better
                    pretraining" - it is a CNN like AlexNet but trained on
                    ImageNet-22k eleven years later.
  4  clip           Image-text pretraining, a different inductive bias again.
  5  siglip         CLIP's stronger successor.
  6  fusion         All backbones' crop features concatenated, then PCA-256
                    inside each fold.  Nearly free once the rest has run.
  7  fusion-loso    Fusion under LOSO.
  8  best-loso      LOSO on whichever single new backbone did best at group5.

HOW TO READ THE END OF IT

The final verdict block compares each backbone's BEST score against AlexNet's
BEST score.  That is deliberate.  The per-model `delta` column inside each
stage compares like against like, which is right for one model but wrong as a
headline: DINOv2's apparent +0.0938 came from comparing against AlexNet's
single worst cell (SVC at pca256, 0.4797, where PCA had wrecked the kernel
scale) while AlexNet's actual best was 0.5563.  Best-against-best cannot be
gamed that way.

The standard error at n=159 manuscripts is +/-0.039.  Nothing smaller than
that is an improvement, however pleasing the sign.  And a maximum taken over
many cells is biased upward even when nothing is really better, so treat a
narrow win over many models as a tie.

USEFUL FLAGS

    --list              show the stages and what is already done, then exit
    --skip clip,siglip  leave stages out
    --redo fusion       run a stage again even though it is marked done
    --only dinov2-loso  run just these stages
    --batch 16          smaller GPU batch if anything runs out of memory
    --no-fp16           full precision, if a backbone produces NaNs

WHAT TO BRING BACK

    results/summary.csv          every run, with deltas
    results/overnight_log.txt    the full transcript
    results/overnight_state.json which stages ran and how long they took
    backbones/*/results.csv, confusion.txt, meta.json

Leave the .npy feature files behind unless you want them; they are large and
regenerable.
"""
import argparse, csv, json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

RESULTS = os.path.join(HERE, "results")
STATE = os.path.join(RESULTS, "overnight_state.json")
LOG = os.path.join(RESULTS, "overnight_log.txt")

SE = 0.039               # binomial standard error at n=159 manuscripts
CHEAP = "LDA,ExtraTrees,LightGBM,SVC_rbf_C10"   # CatBoost alone is ~2h at LOSO
FUSE_FROM = ["dinov2", "convnextv2", "clip", "siglip", "alexnet"]

_fh = None


# --------------------------------------------------------------------- io
def say(msg=""):
    print(msg, flush=True)
    if _fh:
        _fh.write(msg + "\n")
        _fh.flush()


def hr(ch="="):
    say(ch * 78)


def hms(minutes):
    m = int(round(minutes))
    return "{}h{:02d}m".format(m // 60, m % 60) if m >= 60 else "{}m".format(m)


def load_state():
    if os.path.exists(STATE):
        try:
            with open(STATE, encoding="utf-8") as fh:
                return json.load(fh)
        except Exception:
            pass
    return {}


def save_state(st):
    os.makedirs(RESULTS, exist_ok=True)
    with open(STATE, "w", encoding="utf-8") as fh:
        json.dump(st, fh, indent=2, sort_keys=True)


# ------------------------------------------------------------- subprocess
def stream(cmd):
    """Run a child process, echoing its output to screen and log as it goes."""
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    # sklearn 1.9 warns once per fold about SVC(probability=True); at 159
    # folds that is 159 copies of the same paragraph in the log.
    env["PYTHONWARNINGS"] = "ignore::FutureWarning"
    p = subprocess.Popen(cmd, cwd=HERE, env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, bufsize=1,
                         universal_newlines=True, encoding="utf-8",
                         errors="replace")
    try:
        for line in p.stdout:
            say(line.rstrip())
    finally:
        p.stdout.close()
    rc = p.wait()
    if rc != 0:
        raise RuntimeError("child process exited with code {}".format(rc))


def run_all(extra, args):
    cmd = [sys.executable, "-u", os.path.join(HERE, "run_all.py")]
    cmd += extra
    cmd += ["--batch", str(args.batch)]
    if args.no_fp16:
        cmd.append("--no-fp16")
    say("  $ " + " ".join(cmd[2:]))
    stream(cmd)


# ----------------------------------------------------------------- fusion
def build_fusion():
    """Concatenate every available backbone's crop features."""
    import numpy as np
    import pipeline

    blocks = []
    for n in FUSE_FROM:
        p = os.path.join(pipeline.BACKBONE_DIR, n, "Xcrop.npy")
        if not os.path.exists(p):
            say("  {:<12} no Xcrop.npy yet - leaving it out".format(n))
            continue
        a = np.load(p).astype(np.float32)
        a /= (np.linalg.norm(a, axis=1, keepdims=True) + 1e-6)
        say("  {:<12} {:>5} dims   {} crops".format(n, a.shape[1], a.shape[0]))
        blocks.append((n, a))

    if len(blocks) < 2:
        raise RuntimeError(
            "fusion needs at least two backbones, found {}".format(len(blocks)))

    rows = {a.shape[0] for _, a in blocks}
    if len(rows) != 1:
        raise RuntimeError("crop counts disagree between backbones: " + str(
            {n: a.shape[0] for n, a in blocks}))

    X = np.concatenate([a for _, a in blocks], axis=1)
    X /= (np.linalg.norm(X, axis=1, keepdims=True) + 1e-6)
    if not np.isfinite(X).all():
        raise RuntimeError("fused features contain NaN or inf")

    folder = os.path.join(pipeline.BACKBONE_DIR, "fusion")
    os.makedirs(folder, exist_ok=True)
    np.save(os.path.join(folder, "Xcrop.npy"), X)
    with open(os.path.join(folder, "meta.json"), "w", encoding="utf-8") as fh:
        json.dump({"sources": [n for n, _ in blocks],
                   "dim": int(X.shape[1]),
                   "crops": int(X.shape[0]),
                   "built": time.strftime("%Y-%m-%d %H:%M:%S")}, fh, indent=2)
    say("  fused -> {} from {}".format(X.shape,
                                       ", ".join(n for n, _ in blocks)))


def stage_fusion(args):
    build_fusion()
    run_all(["--only", "fusion", "--reps", "pca256"], args)


def stage_fusion_loso(args):
    run_all(["--loso", "--only", "fusion", "--reps", "pca256",
             "--models", CHEAP], args)


# -------------------------------------------------------- dynamic best-loso
def best_group5_backbone(exclude=("alexnet", "dinov2", "fusion")):
    """Highest source-level group5 macro-F1 among the newly run backbones."""
    p = os.path.join(RESULTS, "summary.csv")
    if not os.path.exists(p):
        return None
    best = None
    with open(p, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r.get("cv") != "group5" or r.get("level") != "source":
                continue
            if r.get("backbone") in exclude:
                continue
            try:
                f1 = float(r["macro_f1"])
            except (KeyError, ValueError, TypeError):
                continue
            if best is None or f1 > best[1]:
                best = (r["backbone"], f1, r.get("model", ""))
    return best


def stage_best_loso(args):
    b = best_group5_backbone()
    if not b:
        say("  no new backbone finished at group5 - nothing to confirm")
        return
    name, f1, model = b
    say("  best new backbone at group5: {} ({} = {:.4f})".format(
        name, model, f1))
    run_all(["--loso", "--only", name, "--skip-extract", "--reps", "pca256",
             "--models", CHEAP], args)


# ---------------------------------------------------------------- verdict
def alexnet_best():
    """AlexNet's best source-level macro-F1 per cv, over ALL 26 models."""
    out = {}
    p = os.path.join(HERE, "data", "baseline_alexnet.csv")
    if not os.path.exists(p):
        return out
    with open(p, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r.get("level") != "source":
                continue
            try:
                f1 = float(r["macro_f1"])
            except (KeyError, ValueError, TypeError):
                continue
            cv = r.get("cv", "")
            if cv not in out or f1 > out[cv][0]:
                out[cv] = (f1, r.get("model", ""), r.get("representation", ""))
    return out


def verdict():
    p = os.path.join(RESULTS, "summary.csv")
    if not os.path.exists(p):
        say("no summary.csv - nothing finished")
        return

    best = {}
    with open(p, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r.get("level") != "source":
                continue
            try:
                f1 = float(r["macro_f1"])
            except (KeyError, ValueError, TypeError):
                continue
            k = (r.get("backbone", ""), r.get("cv", ""))
            if k not in best or f1 > best[k][0]:
                best[k] = (f1, r.get("model", ""), r.get("representation", ""))

    ab = alexnet_best()
    hr()
    say("VERDICT - each backbone's BEST against AlexNet's BEST")
    hr()
    for cv in ["group5", "loso159"]:
        ref = ab.get(cv)
        if not ref:
            continue
        say("")
        say("  {}   AlexNet best = {:.4f}  ({} / {}, best of 26 models)"
            .format(cv, ref[0], ref[1], ref[2]))
        say("  " + "-" * 72)
        say("  {:<12}{:>9}{:>10}  {:<14}{:<10}{}".format(
            "backbone", "best", "vs alex", "model", "repr", "reading"))
        rows = sorted([(k[0], v) for k, v in best.items() if k[1] == cv],
                      key=lambda t: -t[1][0])
        for name, (f1, model, rep) in rows:
            if name == "alexnet":
                continue
            d = f1 - ref[0]
            if d >= SE:
                note = "CLEARS the noise floor"
            elif d <= -SE:
                note = "clearly worse"
            else:
                note = "tie (inside +/-{:.3f})".format(SE)
            say("  {:<12}{:>9.4f}{:>+10.4f}  {:<14}{:<10}{}".format(
                name, f1, d, model, rep, note))

    say("")
    say("  Reminder: +/-{:.3f} is one standard error at n=159 manuscripts,"
        .format(SE))
    say("  and these 'best' figures are maxima over many models, which is")
    say("  biased upward even when nothing is genuinely better.  A backbone")
    say("  that wins by less than 0.04 has not been shown to be better.")
    say("  loso159 is the number to trust: group5 trains on smaller folds and")
    say("  has flattered every change tried on this dataset so far.")
    hr()


# ------------------------------------------------------------------- main
def build_stages(args):
    return [
        dict(key="alexnet", est=12,
             title="AlexNet control - re-extract so fusion can include it",
             fn=lambda: run_all(["--only", "alexnet"], args)),
        dict(key="dinov2-loso", est=50,
             title="DINOv2 under leave-one-manuscript-out (no extraction)",
             fn=lambda: run_all(["--loso", "--skip-extract", "--only",
                                 "dinov2", "--reps", "pca256",
                                 "--models", CHEAP], args)),
        dict(key="convnextv2", est=95,
             title="ConvNeXt-V2 Base - modern CNN, extraction + group5",
             fn=lambda: run_all(["--only", "convnextv2"], args)),
        dict(key="clip", est=135,
             title="CLIP ViT-B/16 - extraction + group5",
             fn=lambda: run_all(["--only", "clip"], args)),
        dict(key="siglip", est=135,
             title="SigLIP ViT-B/16 - extraction + group5",
             fn=lambda: run_all(["--only", "siglip"], args)),
        dict(key="fusion", est=20,
             title="All backbones concatenated - group5",
             fn=lambda: stage_fusion(args)),
        dict(key="fusion-loso", est=50,
             title="Fusion under leave-one-manuscript-out",
             fn=lambda: stage_fusion_loso(args)),
        dict(key="best-loso", est=50,
             title="LOSO on the best new single backbone",
             fn=lambda: stage_best_loso(args)),
    ]


def main():
    global _fh
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--skip", default="")
    ap.add_argument("--redo", default="")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--no-fp16", action="store_true")
    args = ap.parse_args()

    stages = build_stages(args)
    state = load_state()

    if args.list:
        print("{:<14}{:>7}  {:<52}{}".format("stage", "est", "what", "status"))
        print("-" * 96)
        for s in stages:
            st = state.get(s["key"], {})
            print("{:<14}{:>7}  {:<52}{}".format(
                s["key"], hms(s["est"]), s["title"], st.get("status", "")))
        return

    only = {x.strip() for x in args.only.split(",") if x.strip()}
    skip = {x.strip() for x in args.skip.split(",") if x.strip()}
    redo = {x.strip() for x in args.redo.split(",") if x.strip()}
    known = {s["key"] for s in stages}
    for group, label in [(only, "--only"), (skip, "--skip"), (redo, "--redo")]:
        bad = group - known
        if bad:
            raise SystemExit("unknown stage(s) for {}: {}   have: {}".format(
                label, ", ".join(sorted(bad)), ", ".join(sorted(known))))

    todo = []
    for s in stages:
        k = s["key"]
        if only and k not in only:
            continue
        if k in skip:
            continue
        if state.get(k, {}).get("status") == "ok" and k not in redo:
            continue
        todo.append(s)

    os.makedirs(RESULTS, exist_ok=True)
    _fh = open(LOG, "a", encoding="utf-8")

    hr()
    say("PROJECT PALM - overnight run   started {}".format(
        time.strftime("%Y-%m-%d %H:%M:%S")))
    hr()
    if not todo:
        say("every stage is already done.  --list to see them, "
            "--redo <stage> to run one again.")
        verdict()
        _fh.close()
        return

    todo_keys = {s["key"] for s in todo}
    done_already = [s["key"] for s in stages
                    if state.get(s["key"], {}).get("status") == "ok"
                    and s["key"] not in todo_keys]
    if done_already:
        say("already done, skipping : " + ", ".join(done_already))
    say("to run                 : " + ", ".join(s["key"] for s in todo))
    say("rough estimate         : {}".format(hms(sum(s["est"] for s in todo))))
    say("")
    say("Safe to stop with Ctrl+C - rerun the same command to carry on.")
    say("")

    t_start = time.time()
    left = sum(s["est"] for s in todo)
    for i, s in enumerate(todo, 1):
        hr()
        say("STAGE {}/{}  {}   (est {}, about {} of work left)".format(
            i, len(todo), s["key"], hms(s["est"]), hms(left)))
        say("  " + s["title"])
        say("  started {}".format(time.strftime("%H:%M:%S")))
        hr("-")
        t0 = time.time()
        try:
            s["fn"]()
            mins = (time.time() - t0) / 60
            state[s["key"]] = {"status": "ok", "minutes": round(mins, 1),
                               "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
            say("")
            say("  {} finished in {}".format(s["key"], hms(mins)))
        except KeyboardInterrupt:
            state[s["key"]] = {"status": "interrupted",
                               "at": time.strftime("%Y-%m-%d %H:%M:%S")}
            save_state(state)
            say("")
            say("interrupted during '{}'.  Everything before it is saved; "
                "rerun to carry on.".format(s["key"]))
            verdict()
            _fh.close()
            return
        except Exception as e:
            mins = (time.time() - t0) / 60
            state[s["key"]] = {"status": "FAILED",
                               "error": "{}: {}".format(type(e).__name__, e),
                               "minutes": round(mins, 1),
                               "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
            say("")
            say("  !! {} FAILED after {}: {}: {}".format(
                s["key"], hms(mins), type(e).__name__, e))
            say("  carrying on with the next stage.")
        save_state(state)
        left -= s["est"]
        say("")

    hr()
    say("ALL STAGES DONE in {}   {}".format(
        hms((time.time() - t_start) / 60),
        time.strftime("%Y-%m-%d %H:%M:%S")))
    failed = [k for k, v in state.items() if v.get("status") == "FAILED"]
    if failed:
        say("FAILED: " + ", ".join(sorted(failed))
            + "   (see results/overnight_state.json for the errors)")
    hr()
    verdict()
    _fh.close()


if __name__ == "__main__":
    main()
