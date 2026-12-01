"""Baselines that use NO image data - the yardstick every model must beat.

    python baselines.py

A macro-F1 of 0.55 sounds respectable until you know what you get for free.
Three free numbers matter here:

  chance          0.2516   four near-equal classes (40/40/40/39)
  majority class           always guess the commonest class
  archive prior            guess each EAP project's commonest class

The third is the important one.  Manuscripts from one EAP project were
photographed in a single session and that project's class mix is lopsided -
EAP10561 is 10 Tantra out of 13, for instance.  A model that learns to
recognise the photo session and apply its class prior scores well without
reading a single character.  It is computed here honestly: the priors come
from each fold's TRAINING manuscripts only.

Run under both CV schemes.  Under group5 the archive prior is available to a
model (other manuscripts from the same project sit in the training fold).
Under project5 whole projects are held out, so it is not.
"""
import collections, csv, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RESULTS = os.path.join(HERE, "results")


def compute(say=print):
    import pipeline
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.metrics import accuracy_score, f1_score

    _, _, yc, gc, classes = pipeline.load_labels()
    pg = pipeline.project_groups()
    rels = list(pipeline.crop_groups(pipeline.load_manifest()).keys())

    ms = {}
    for i in range(len(yc)):
        ms.setdefault(gc[i], (int(yc[i]), int(pg[i])))
    n = len(ms)
    cnt = collections.Counter(y for y, _ in ms.values())

    rows = []
    rows.append(("uniform chance", "-", 1.0 / len(classes), float("nan")))
    maj = max(cnt.values()) / n
    majf1 = 2 * maj / (1 + maj) / len(classes)
    rows.append(("majority class", "-", maj, majf1))

    for gname, groups in [("group5", gc), ("project5", pg)]:
        sp, st = [], []
        X0 = np.zeros((len(yc), 1))
        for tr, te in StratifiedGroupKFold(5, shuffle=True,
                                           random_state=0).split(X0, yc,
                                                                 groups):
            prior = collections.defaultdict(collections.Counter)
            seen = set()
            for i in tr:
                if gc[i] in seen:
                    continue
                seen.add(gc[i])
                prior[int(pg[i])][int(yc[i])] += 1
            glob = collections.Counter(int(yc[i]) for i in tr
                                       ).most_common(1)[0][0]
            for s in np.unique(gc[te]):
                m = gc[te] == s
                a = int(pg[te][m][0])
                sp.append(prior[a].most_common(1)[0][0] if prior.get(a)
                          else glob)
                st.append(int(yc[te][m][0]))
        rows.append(("archive prior", gname,
                     accuracy_score(st, sp),
                     f1_score(st, sp, average="macro")))

    say("  {:<18}{:<10}{:>10}{:>10}".format("baseline", "cv", "acc", "macroF1"))
    say("  " + "-" * 48)
    for name, cv, a, f in rows:
        say("  {:<18}{:<10}{:>10.4f}{:>10}".format(
            name, cv, a, "{:.4f}".format(f) if f == f else "-"))

    os.makedirs(RESULTS, exist_ok=True)
    out = os.path.join(RESULTS, "baselines.csv")
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["baseline", "cv", "accuracy", "macro_f1", "manuscripts"])
        for name, cv, a, f in rows:
            w.writerow([name, cv, "%.4f" % a,
                        "" if f != f else "%.4f" % f, n])
    say("  written to " + out)
    return rows


if __name__ == "__main__":
    compute()
