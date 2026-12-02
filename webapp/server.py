"""Project Palm - interactive demo server.

    python webapp/server.py            then open http://localhost:8765

No extra packages: Python's own http.server.  Every number the page shows is
computed here by the project's real code:

    scripts/palm_v2.py   find_leaf, tile_boxes, informative_tiles, MAX_TILES
    preprocessing        Resize(224) -> ToTensor -> Normalize(model mean/std),
                         exactly as other_laptop/pipeline.extract
    features             frozen DINOv2 ViT-B/14, CLS + mean of patch tokens
    pooling              L2 each tile -> mean -> L2  (pipeline.pool)
    classifier           presentation/final/model/palm_dinov2_svc.pkl
    manuscript           argmax of the MEAN page probability (done in the page)

POST /api/process streams one JSON line per pipeline stage AS IT FINISHES, so
the browser can never animate a stage before the real work for it is done.
"""
import base64
import csv
import io
import json
import os
import sys
import threading
import time
import traceback
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

os.environ.setdefault("HF_HUB_OFFLINE", "1")          # weights are cached
HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
OTHER = os.path.join(PROJ, "other_laptop")
os.environ.setdefault("PALM_DATA", os.path.join(OTHER, "data_merged"))
sys.path.insert(0, os.path.join(PROJ, "scripts"))
sys.path.insert(0, OTHER)

import numpy as np                                     # noqa: E402
from PIL import Image, ImageOps                        # noqa: E402
import palm_v2                                         # noqa: E402

STATIC = os.path.join(HERE, "static")
MODEL_PATH = os.path.join(PROJ, "presentation", "final", "model",
                          "palm_dinov2_svc.pkl")
PORT = int(os.environ.get("PALM_PORT", "8765"))
MAX_BYTES = 40 * 1024 * 1024
MIN_SIDE = 64
HERO = "EAP1260501"

S = {"ready": False, "error": None, "samples": []}
GPU_LOCK = threading.Lock()


# ------------------------------------------------------------------ helpers
def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def b64img(im, fmt="JPEG", max_w=None, q=86):
    if max_w and im.size[0] > max_w:
        im = im.resize((max_w, max(1, round(im.size[1] * max_w / im.size[0]))),
                       Image.LANCZOS)
    buf = io.BytesIO()
    if fmt == "JPEG":
        im.convert("RGB").save(buf, "JPEG", quality=q)
        mime = "image/jpeg"
    else:
        im.save(buf, "PNG")
        mime = "image/png"
    return "data:%s;base64,%s" % (mime, base64.b64encode(buf.getvalue()).decode())


def q8(v):
    """1-D float vector -> int8 bytes (scaled to its own max), base64."""
    v = np.asarray(v, dtype=np.float32)
    m = float(np.abs(v).max()) or 1.0
    return base64.b64encode(np.clip(np.round(v / m * 127), -127, 127)
                            .astype(np.int8).tobytes()).decode()


def leaf_mask(img):
    """The detector's own colour mask (same rule and Otsu re-split as
    palm_v2.find_leaf), returned as an RGBA overlay for display."""
    H, Sat, V, sc = palm_v2._hsv(img)
    hue_ok = (H >= palm_v2.HUE_LO) & (H <= palm_v2.HUE_HI) & (V >= palm_v2.LEAF_V_MIN)
    mask = hue_ok & (Sat >= palm_v2.LEAF_S_MIN)
    resplit = False
    if mask.mean() > palm_v2.ADAPT_COVER and hue_ok.any():
        t = max(palm_v2.LEAF_S_MIN, palm_v2._otsu(Sat[hue_ok]))
        adapted = hue_ok & (Sat >= t)
        if adapted.mean() > 0.002:
            mask, resplit = adapted, True
    rgba = np.zeros(mask.shape + (4,), np.uint8)
    rgba[mask] = (217, 164, 78, 170)
    return Image.fromarray(rgba, "RGBA"), float(mask.mean()), resplit


# ------------------------------------------------------------------ startup
def load():
    try:
        import pickle
        import torch
        import timm
        from torchvision import transforms

        t0 = time.time()
        with open(MODEL_PATH, "rb") as fh:
            blob = pickle.load(fh)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        vit = timm.create_model(blob["backbone"], pretrained=True, num_classes=0,
                                img_size=blob["img_size"]).eval().to(dev)
        for p in vit.parameters():
            p.requires_grad_(False)
        cfg = timm.data.resolve_model_data_config(vit)
        mean, std = list(cfg["mean"]), list(cfg["std"])
        img = blob["img_size"]
        prep = transforms.Compose([transforms.Resize((img, img)),
                                   transforms.ToTensor(),
                                   transforms.Normalize(mean, std)])
        with torch.no_grad():                                   # warm-up
            vit.forward_features(torch.zeros(1, 3, img, img, device=dev))
        S.update(blob=blob, vit=vit, dev=dev, prep=prep, mean=mean, std=std,
                 img=img, torch=torch, classes=list(blob["classes"]),
                 gpu=(torch.cuda.get_device_name(0) if dev == "cuda" else "CPU"))
        S["ready"] = True
        log("model ready on %s in %.1f s" % (S["gpu"], time.time() - t0))
    except Exception as e:                                     # noqa: BLE001
        S["error"] = "%s: %s" % (type(e).__name__, e)
        traceback.print_exc()
        return
    try:
        S["samples"] = find_samples()
        log("%d held-out sample manuscripts with raw photographs" % len(S["samples"]))
    except Exception:                                          # noqa: BLE001
        traceback.print_exc()


def find_samples():
    """Test-split manuscripts (never trained on) that still have their raw
    photographs on disk.  The split is the one report_figs.py used: the same
    StratifiedGroupKFold(5, shuffle, seed 0), fold 0."""
    import pipeline
    from sklearn.model_selection import StratifiedGroupKFold

    _, _, yc, gc, classes = pipeline.load_labels()
    src = {}
    with open(os.path.join(pipeline.DATA, "tiles_manifest.csv"),
              encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            src[r["path"]] = r["source"]
    crop_src = np.array([src[p] for p in
                         pipeline.crop_groups(pipeline.load_manifest()).keys()])
    X = np.load(os.path.join(pipeline.load_spec("dinov2_v3").FOLDER, "Xcrop.npy"),
                mmap_mode="r")
    _, test = next(StratifiedGroupKFold(5, shuffle=True, random_state=0)
                   .split(np.zeros((len(yc), 1)), yc, gc))
    test_src = sorted(set(crop_src[test]))

    model = S["blob"]["pipeline"]
    out = []
    for m in test_src:
        rows = np.where(crop_src == m)[0]
        label = classes[yc[rows[0]]]
        folder = os.path.join(PROJ, "New Dataset", label, m)
        if not os.path.isdir(folder):
            continue
        files = sorted(f for f in os.listdir(folder)
                       if f.lower().endswith((".jpg", ".jpeg", ".png")))
        if not files:
            continue
        Xm = np.asarray(X[rows], np.float64)
        Xm /= np.maximum(np.linalg.norm(Xm, axis=1, keepdims=True), 1e-12)
        pm = model.predict_proba(Xm).mean(0)
        out.append({"id": m, "label": label, "pages": len(files),
                    "files": files,
                    "cached_pred": classes[int(pm.argmax())],
                    "cached_conf": round(float(pm.max()), 3),
                    "hero": m == HERO})
    # the hero first, then one per class, then the rest
    out.sort(key=lambda s: (not s["hero"], s["label"], -s["pages"]))
    return out


# ------------------------------------------------------------------ pipeline
def process(raw, name, cropped, emit):
    torch = S["torch"]
    classes = S["classes"]
    t_all = time.time()

    # 0. decode -----------------------------------------------------------
    try:
        im = Image.open(io.BytesIO(raw))
        im.load()
        im = ImageOps.exif_transpose(im).convert("RGB")
    except Exception:                                          # noqa: BLE001
        emit({"stage": "error", "at": "upload", "code": "corrupt",
              "message": "This file could not be read as an image (corrupted or not a JPG/PNG)."})
        return
    W, H = im.size
    if min(W, H) < MIN_SIDE:
        emit({"stage": "error", "at": "upload", "code": "small",
              "message": "Image is only %d x %d px - too small to contain a readable leaf." % (W, H)})
        return
    emit({"stage": "received", "name": name, "w": W, "h": H,
          "image": b64img(im, max_w=1400)})

    # 1. detection ----------------------------------------------------------
    t0 = time.time()
    if cropped:
        box, info = (0, 0, W, H), None
        emit({"stage": "detection", "skipped": True, "box": list(box),
              "ms": 0})
    else:
        mask_im, cover, resplit = leaf_mask(im)
        try:
            box, info = palm_v2.find_leaf(im)
        except ValueError:
            emit({"stage": "error", "at": "detection", "code": "noleaf",
                  "mask": b64img(mask_im, "PNG"), "cover": round(cover, 3),
                  "message": "No palm leaf found - no region passed the hue-purity test (>= 0.62)."})
            return
        emit({"stage": "detection", "skipped": False, "box": list(box),
              "info": info, "mask": b64img(mask_im, "PNG"),
              "cover": round(cover, 3), "resplit": resplit,
              "rule": {"hue": [palm_v2.HUE_LO, palm_v2.HUE_HI],
                       "s_min": palm_v2.LEAF_S_MIN, "v_min": palm_v2.LEAF_V_MIN,
                       "min_purity": palm_v2.MIN_PURITY},
              "ms": round((time.time() - t0) * 1000)})

    # 2. crop ------------------------------------------------------------------
    leaf = im.crop(box)
    lw, lh = leaf.size
    if min(lw, lh) < 32:
        emit({"stage": "error", "at": "cropping", "code": "small",
              "message": "The detected leaf is only %d x %d px - too small to tile." % (lw, lh)})
        return
    emit({"stage": "crop", "w": lw, "h": lh, "crop": b64img(leaf, max_w=1800)})

    # 3. tiling ---------------------------------------------------------------
    cand = palm_v2.tile_boxes(lw, lh)
    g = np.asarray(leaf.convert("L"), dtype=np.float32)
    stds = [float(g[t[1]:t[3], t[0]:t[2]].std()) for t in cand]
    kept = palm_v2.informative_tiles(leaf, cand)
    capped = len(kept) > palm_v2.MAX_TILES
    kept = kept[:palm_v2.MAX_TILES]
    kept_idx = [cand.index(t) for t in kept]
    if not kept:
        emit({"stage": "error", "at": "tiling", "code": "blank",
              "message": "Every tile is blank (pixel std < %g) - nothing written to classify."
                         % palm_v2.MIN_STD})
        return
    side = min(lw, lh)
    tiles = [leaf.crop(t) for t in kept]
    emit({"stage": "tiling", "side": side,
          "stride": max(1, int(side * (1 - palm_v2.OVERLAP))),
          "overlap": palm_v2.OVERLAP, "min_std": palm_v2.MIN_STD,
          "max_tiles": palm_v2.MAX_TILES, "capped": capped,
          "boxes": [list(t) for t in cand], "stds": [round(s, 1) for s in stds],
          "kept_idx": kept_idx,
          "tiles": [b64img(t.resize((160, 160), Image.LANCZOS), q=82) for t in tiles]})

    # 4. preprocessing (the real transform) ------------------------------------
    x = torch.stack([S["prep"](t) for t in tiles])          # (n,3,224,224)
    mean = torch.tensor(S["mean"]).view(1, 3, 1, 1)
    std = torch.tensor(S["std"]).view(1, 3, 1, 1)
    resized = (x * std + mean).clamp(0, 1)                     # what Resize made
    nvis = ((x.clamp(-2.5, 2.5) + 2.5) / 5.0)                  # normalised values
    to_im = lambda t: Image.fromarray(                         # noqa: E731
        (t.permute(1, 2, 0).numpy() * 255).astype(np.uint8))
    emit({"stage": "preprocess", "size": S["img"], "mean": S["mean"],
          "std": S["std"], "shape": list(x.shape),
          "resized": [b64img(to_im(t), q=82) for t in resized],
          "normalised": [b64img(to_im(t), q=82) for t in nvis],
          "ranges": [[round(float(t.min()), 2), round(float(t.max()), 2)] for t in x]})

    # 5. frozen DINOv2 -----------------------------------------------------------
    t0 = time.time()
    try:
        with GPU_LOCK, torch.no_grad(), torch.autocast(
                device_type="cuda", dtype=torch.float16, enabled=S["dev"] == "cuda"):
            tok = S["vit"].forward_features(x.to(S["dev"]))
        tok = tok.float().cpu().numpy()                        # (n,257,768)
    except Exception as e:                                     # noqa: BLE001
        emit({"stage": "error", "at": "classification", "code": "model",
              "message": "The model failed on this page: %s" % e})
        return
    ms_model = round((time.time() - t0) * 1000)
    feats = np.concatenate([tok[:, 0], tok[:, 1:].mean(1)], 1)   # (n,1536)
    if not np.isfinite(feats).all():
        emit({"stage": "error", "at": "classification", "code": "model",
              "message": "The model produced non-finite values on this page."})
        return

    # patch-token map: PCA of this page's patch tokens -> RGB, 16x16 per tile
    P = tok[:, 1:].reshape(-1, tok.shape[2])
    P = P - P.mean(0)
    _, _, Vt = np.linalg.svd(P[:: max(1, len(P) // 4000)], full_matrices=False)
    C = P @ Vt[:3].T
    C = (C - C.min(0)) / (np.ptp(C, 0) + 1e-6)
    grid = int(round((tok.shape[1] - 1) ** 0.5))
    maps = [b64img(Image.fromarray((c.reshape(grid, grid, 3) * 255).astype(np.uint8)),
                   "PNG") for c in C.reshape(len(tiles), -1, 3)]

    # 6. pooling + classifier (the saved pipeline) ------------------------------
    f = feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-6)
    v = f.mean(0)
    v = v / (np.linalg.norm(v) + 1e-6)
    pipe = S["blob"]["pipeline"]
    v64 = v[None].astype(np.float64)
    probs = pipe.predict_proba(v64)[0]
    pca = pipe.named_steps["pca"].transform(v64)[0]
    dec = pipe.decision_function(v64)[0]
    tile_probs = pipe.predict_proba(f.astype(np.float64))      # each tile alone
    k = int(probs.argmax())
    emit({"stage": "classify", "dim": int(feats.shape[1]), "grid": grid,
          "tokens": int(tok.shape[1]), "ms_model": ms_model,
          "maps": maps, "tile_vecs": [q8(t) for t in f], "page_vec": q8(v),
          "pca": [round(float(a), 4) for a in pca],
          "n_components": int(len(pca)),
          "decision": [round(float(a), 3) for a in np.atleast_1d(dec)],
          "probs": [round(float(p), 4) for p in probs],
          "tile_probs": [[round(float(p), 4) for p in r] for r in tile_probs],
          "pred": classes[k], "pred_idx": k,
          "ms_total": round((time.time() - t_all) * 1000)})
    emit({"stage": "done"})


# ------------------------------------------------------------------ http
class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, fmt, *a):                            # quieter log
        if "/api/process" in (self.path or ""):
            log("process", *a)

    def _send(self, code, body, ctype="application/json"):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        if u.path == "/api/status":
            return self._send(200, {
                "ready": S["ready"], "error": S["error"],
                "device": S.get("gpu"), "classes": S.get("classes"),
                "backbone": S.get("blob", {}).get("backbone") if S["ready"] else None,
                "hyper": S.get("blob", {}).get("hyperparameters") if S["ready"] else None,
                "samples": [{k: s[k] for k in ("id", "label", "pages", "cached_pred",
                                               "cached_conf", "hero")}
                            for s in S["samples"]]})
        if u.path == "/api/sample":
            q = urllib.parse.parse_qs(u.query)
            sid, i = q.get("id", [""])[0], int(q.get("i", ["0"])[0])
            s = next((s for s in S["samples"] if s["id"] == sid), None)
            if not s or not 0 <= i < len(s["files"]):
                return self._send(404, {"error": "no such sample page"})
            p = os.path.join(PROJ, "New Dataset", s["label"], s["id"], s["files"][i])
            with open(p, "rb") as fh:
                data = fh.read()
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("X-Filename", urllib.parse.quote(
                "%s_page%02d.jpg" % (s["id"], i + 1)))
            self.end_headers()
            self.wfile.write(data)
            return
        rel = "index.html" if u.path in ("/", "") else u.path.lstrip("/")
        path = os.path.normpath(os.path.join(STATIC, rel))
        if not path.startswith(STATIC) or not os.path.isfile(path):
            return self._send(404, b"not found", "text/plain")
        ctype = {".html": "text/html; charset=utf-8", ".css": "text/css",
                 ".js": "application/javascript", ".svg": "image/svg+xml",
                 ".png": "image/png"}.get(os.path.splitext(path)[1],
                                          "application/octet-stream")
        with open(path, "rb") as fh:
            self._send(200, fh.read(), ctype)

    def do_POST(self):
        u = urllib.parse.urlparse(self.path)
        if u.path != "/api/process":
            return self._send(404, {"error": "unknown endpoint"})
        if not S["ready"]:
            return self._send(503, {"error": S["error"] or "model still loading"})
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0:
            return self._send(400, {"error": "empty upload"})
        if n > MAX_BYTES:
            return self._send(413, {"error": "file larger than 40 MB"})
        raw = self.rfile.read(n)
        q = urllib.parse.parse_qs(u.query)
        cropped = q.get("cropped", ["0"])[0] == "1"
        name = urllib.parse.unquote(self.headers.get("X-Filename") or "page")

        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

        def emit(obj):
            self.wfile.write((json.dumps(obj) + "\n").encode())
            self.wfile.flush()

        try:
            process(raw, name, cropped, emit)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:                                 # noqa: BLE001
            traceback.print_exc()
            try:
                emit({"stage": "error", "at": "classification", "code": "server",
                      "message": "Unexpected error: %s" % e})
            except Exception:                                  # noqa: BLE001
                pass


def main():
    threading.Thread(target=load, daemon=True).start()
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    log("Project Palm demo on http://localhost:%d  (model loading...)" % PORT)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
