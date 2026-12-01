"""Merge the three stage result files into one table.

    python merge_results.py

The stages were written with different schemas:

    stage 1/2 : model, level, accuracy, macro_f1, train_acc, gap, seconds
    stage 3   : model, features, cv, level, accuracy, macro_f1, roc_auc,
                train_acc, seconds

and they also differ in what a row *means*.  Stages 1-2 classify individual
TILES and then vote up to crop and source; stage 3 classifies one pooled
vector per CROP and votes up to source.  Columns `unit` and `representation`
below keep that distinction explicit so the merged rows are not mistaken for
like-for-like.

train_acc / roc_auc / seconds describe the whole run, not one level, so they
are propagated to every level row of that run instead of being left blank.

Sources: features_v2 stages 1-3, post_relu/results_top5.csv and
         pca_whitening/results_whitening.csv.

Output: features_v2/all_results.csv
"""
import csv, os
from collections import defaultdict

OUT = r"C:\Users\sohan\OneDrive\Documents\Projects\Project Palm\alexnet\features_v2"
DEST = os.path.join(OUT, "all_results.csv")

COLS = ["stage", "unit", "representation", "model", "cv", "level",
        "accuracy", "macro_f1", "roc_auc", "train_acc", "seconds"]


def rows_12(fname, stage, representation):
    """Stage 1 and 2: tile-level models, fixed representation, 5-fold group CV."""
    out = []
    for r in csv.DictReader(open(os.path.join(OUT, fname), encoding="utf-8")):
        out.append({
            "stage": stage, "unit": "tile", "representation": representation,
            "model": r["model"], "cv": "group5", "level": r["level"],
            "accuracy": r["accuracy"], "macro_f1": r["macro_f1"],
            "roc_auc": "", "train_acc": r.get("train_acc", ""),
            "seconds": r["seconds"],
        })
    return out


def rows_3(fname, stage="3", base=None, suffix=""):
    """Crop-pooled vectors; representation and cv vary per row.

    Stage 3 and the two later experiments (post_relu, pca_whitening) were
    written with an identical schema, so one reader serves all three.
    `base` is the experiment folder; `suffix` is appended to the
    representation so a post-ReLU pca256 row can never be confused with the
    pre-ReLU pca256 row of the same model.  The whitening runs need no
    suffix - they already write pca256w / pca128w / pca64w.
    """
    out = []
    path = os.path.join(base or OUT, fname)
    if not os.path.exists(path):
        print("! missing, skipped: " + path)
        return out
    for r in csv.DictReader(open(path, encoding="utf-8")):
        out.append({
            "stage": stage, "unit": "crop_pooled",
            "representation": r["features"] + suffix, "model": r["model"],
            "cv": r["cv"], "level": r["level"],
            "accuracy": r["accuracy"], "macro_f1": r["macro_f1"],
            "roc_auc": r.get("roc_auc", ""), "train_acc": r.get("train_acc", ""),
            "seconds": r["seconds"],
        })
    return out


ROOT = os.path.dirname(OUT)
rows = (rows_12("results_stage1_full_tiles.csv", "1", "full4096")
        + rows_12("results_stage2_pca256.csv", "2", "pca256")
        + rows_3("results_stage3_crop.csv")
        + rows_3("results_top5.csv", "relu",
                 os.path.join(ROOT, "post_relu"), "_relu")
        + rows_3("results_whitening.csv", "white",
                 os.path.join(ROOT, "pca_whitening")))

# train_acc / roc_auc / seconds are run-level: fill them across the run's levels
runs = defaultdict(list)
for r in rows:
    runs[(r["stage"], r["representation"], r["model"], r["cv"])].append(r)
for group in runs.values():
    for field in ("train_acc", "roc_auc", "seconds"):
        vals = [g[field] for g in group if g[field] not in ("", None)]
        if vals:
            for g in group:
                g[field] = vals[0]

order = {"tile": 0, "crop": 1, "source": 2}
rows.sort(key=lambda r: (r["stage"], r["cv"], r["representation"],
                         r["model"].lower(), order.get(r["level"], 9)))

with open(DEST, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, COLS)
    w.writeheader()
    w.writerows(rows)

print(f"{len(rows)} rows -> {DEST}")
src = [r for r in rows if r["level"] == "source"]
print(f"{len(src)} source-level runs, {len(set(r['model'] for r in rows))} distinct models\n")
print("TOP 10 BY SOURCE MACRO-F1")
print(f"  {'stage':<6}{'cv':<9}{'repr':<10}{'model':<22}{'acc':>7}{'F1':>8}")
for r in sorted(src, key=lambda r: -float(r["macro_f1"]))[:10]:
    print(f"  {r['stage']:<6}{r['cv']:<9}{r['representation']:<10}"
          f"{r['model']:<22}{float(r['accuracy']):>7.4f}{float(r['macro_f1']):>8.4f}")
