"""Preflight check - run this FIRST on the new machine.

    python check_setup.py

Verifies, in order:
  1. Python and the required packages
  2. GPU presence, and whether torch can actually use it
  3. That every backbone's model id is real (offline - no weights downloaded)
  4. That the exported data is complete and self-consistent
  5. Free disk space

Writes nothing.  The point is to fail in ten seconds instead of two hours.

The most common failure by far is a CPU-only torch build: `pip install torch`
without the CUDA index URL gives you a torch that reports cuda unavailable
even on a machine with a perfectly good GPU.  This script catches exactly
that, because it is what happened on the original laptop - every extraction
run there had been using the CPU while a GTX 1650 sat idle.
"""
import os, shutil, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

PASS, FAIL, WARN = [], [], []


def ok(m):
    print("  [ok]   " + m)
    PASS.append(m)


def bad(m):
    print("  [FAIL] " + m)
    FAIL.append(m)


def warn(m):
    print("  [warn] " + m)
    WARN.append(m)


# ---------------------------------------------------------------- 1 packages
print("\n1. PACKAGES")
print("   " + "-" * 60)

v = sys.version_info
if v >= (3, 9):
    ok("python {}.{}.{}".format(v.major, v.minor, v.micro))
else:
    bad("python {}.{} is too old, need 3.9+".format(v.major, v.minor))

REQUIRED = ["numpy", "torch", "torchvision", "timm", "sklearn", "PIL"]
OPTIONAL = ["lightgbm", "catboost"]

for mod in REQUIRED:
    try:
        m = __import__(mod)
        ok("{:<12} {}".format(mod, getattr(m, "__version__", "?")))
    except ImportError:
        bad("{:<12} MISSING - pip install -r requirements.txt".format(mod))

for mod in OPTIONAL:
    try:
        m = __import__(mod)
        ok("{:<12} {}".format(mod, getattr(m, "__version__", "?")))
    except ImportError:
        warn("{:<12} missing - that model will be skipped".format(mod))

# ---------------------------------------------------------------- 2 gpu
print("\n2. GPU")
print("   " + "-" * 60)

batch_hint = 32
try:
    import torch
    print("  torch {}   cuda build {}".format(
        torch.__version__, torch.version.cuda or "NONE (cpu-only build)"))
    if torch.cuda.is_available():
        i = torch.cuda.current_device()
        name = torch.cuda.get_device_name(i)
        gb = torch.cuda.get_device_properties(i).total_memory / 1024 ** 3
        cap = torch.cuda.get_device_capability(i)
        ok("{}  {:.1f} GB  sm_{}{}".format(name, gb, cap[0], cap[1]))
        try:
            a = torch.randn(1024, 1024, device="cuda")
            _ = (a @ a).sum().item()
            torch.cuda.synchronize()
            ok("a real GPU matmul succeeded")
        except Exception as e:
            bad("GPU present but a matmul failed: {}".format(e))
        if gb < 5:
            batch_hint = 16
            warn("under 5 GB VRAM - use --batch 16")
        elif gb < 9:
            batch_hint = 32
        else:
            batch_hint = 64
    else:
        found = shutil.which("nvidia-smi")
        if found:
            bad("an NVIDIA driver is installed but torch cannot use the GPU - "
                "this is a CPU-ONLY TORCH BUILD")
            print("         fix:  pip uninstall -y torch torchvision")
            print("               pip install torch torchvision "
                  "--index-url https://download.pytorch.org/whl/cu126")
        else:
            warn("no GPU detected - extraction will run on CPU and take "
                 "many hours")
except ImportError:
    bad("torch not installed")

# ---------------------------------------------------------------- 3 models
print("\n3. BACKBONE MODEL IDS  (offline check, no weights downloaded)")
print("   " + "-" * 60)

try:
    import pipeline
    names = pipeline.list_backbones()
    if not names:
        bad("no backbones found under backbones/")
    for n in names:
        sp = pipeline.load_spec(n)
        if getattr(sp, "KIND", "timm") == "alexnet":
            ok("{:<12} torchvision alexnet".format(n))
            continue
        if getattr(sp, "KIND", "timm") == "precomputed":
            ok("{:<12} precomputed (built from other backbones)".format(n))
            continue
        try:
            import timm
            kw = dict(pretrained=False, num_classes=0)
            kw.update(getattr(sp, "CREATE_KWARGS", {}) or {})
            timm.create_model(sp.TIMM_ID, **kw)
            ok("{:<12} {}".format(n, sp.TIMM_ID))
        except Exception as e:
            bad("{:<12} {} -> {}: {}".format(n, sp.TIMM_ID,
                                             type(e).__name__, e))
            try:
                import timm
                stem = sp.TIMM_ID.split(".")[0].rsplit("_", 1)[0]
                near = timm.list_models(stem + "*", pretrained=True)[:6]
                if near:
                    print("         similar available: " + ", ".join(near))
            except Exception:
                pass
except Exception as e:
    bad("could not load pipeline.py: {}: {}".format(type(e).__name__, e))

# ---------------------------------------------------------------- 4 data
print("\n4. DATA")
print("   " + "-" * 60)

try:
    import pipeline
    if pipeline.verify_data():
        ok("data verified")
    else:
        bad("data verification failed - see the FAIL lines above")
except Exception as e:
    bad("data check crashed: {}: {}".format(type(e).__name__, e))

# ---------------------------------------------------------------- 5 disk
print("\n5. DISK")
print("   " + "-" * 60)

try:
    free = shutil.disk_usage(HERE).free / 1024 ** 3
    # 58071 tiles x 1536 dims x 2 bytes = 0.18 GB per ViT backbone, plus the
    # pooled crop file; five backbones with headroom is comfortably under 3 GB
    if free >= 5:
        ok("{:.1f} GB free - plenty".format(free))
    elif free >= 2:
        warn("{:.1f} GB free - enough, but tight".format(free))
    else:
        bad("{:.1f} GB free - need about 2 GB for features".format(free))
except Exception as e:
    warn("could not check disk: {}".format(e))

# ---------------------------------------------------------------- verdict
print("\n" + "=" * 68)
if FAIL:
    print("NOT READY - {} problem(s) to fix:".format(len(FAIL)))
    for m in FAIL:
        print("   - " + m)
    print("=" * 68)
    sys.exit(1)

print("READY" + ("  ({} warning(s))".format(len(WARN)) if WARN else ""))
for m in WARN:
    print("   - " + m)
print("=" * 68)
print("""
Next, in order:

  python run_all.py --only alexnet --limit 2000    quick smoke test, ~1 min
  python run_all.py --only alexnet                 the CONTROL - must give
                                                   about 0.5407 for LDA
  python run_all.py --batch {}                      everything else
""".format(batch_hint))
