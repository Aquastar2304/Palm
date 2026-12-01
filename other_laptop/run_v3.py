# -*- coding: utf-8 -*-
"""The same nested-CV test as before, on the merged 345-manuscript dataset.

Identical protocol to run_tonight.py's headline number:
  * DINOv2 ViT-B/14, frozen, cls+mean pooling, 224px
  * crop-level features, L2 normalised
  * outer StratifiedGroupKFold(5, shuffle, random_state=SEED) grouped by
    MANUSCRIPT - no archive grouping anywhere
  * inner StratifiedGroupKFold(3) grid search over
        pca {64,128,256} x C {1,10,100} x gamma {scale,0.01,0.1,0.3}
  * a manuscript's prediction is the mean probability over its crops
  * macro-F1 over manuscripts

    python run_v3.py                # extract if needed, then evaluate
    python run_v3.py --seeds 5      # repeat over 5 fold partitions
    python run_v3.py --skip-extract
"""
import os, sys, time, argparse

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault('PALM_DATA', os.path.join(HERE, 'data_merged'))
sys.path.insert(0, HERE)
import numpy as np
import pipeline
sys.stdout.reconfigure(encoding='utf-8')

BACKBONE = 'dinov2_v3'
SEED = 0
# loky worker processes deadlock on Windows during the handshake, so the
# inner grid search runs on threads instead: SVC and BLAS both release the
# GIL, giving the same parallelism with no processes to hang on.
N_JOBS = 8
OUTDIR = os.path.join(HERE, 'results')


def l2(X):
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(n, 1e-12)


def nested_svc(X, y, g, splits, seed, clf='svc'):
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import Normalizer
    from sklearn.decomposition import PCA
    from sklearn.svm import SVC
    from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
    from sklearn.metrics import f1_score
    from joblib import parallel_backend

    if clf == 'lgbm':
        # Gradient boosting is scale-invariant and reads heterogeneous NAMED
        # features natively, where PCA + L2 + RBF discards their physical
        # scale.  Same splits, same manuscript aggregation, same seeds - the
        # classifier is the only thing that differs, which is what makes the
        # comparison against the SVC number meaningful.
        import lightgbm as lgb
        pipe = Pipeline([('clf', lgb.LGBMClassifier(
            n_estimators=400, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.7, random_state=seed, verbose=-1, n_jobs=1))])
        grid = {'clf__num_leaves': [15, 31, 63],
                'clf__learning_rate': [0.05, 0.1]}
    else:
        pipe = Pipeline([('pca', PCA(svd_solver='randomized',
                                     random_state=seed)),
                         ('l2', Normalizer()),
                         ('clf', SVC(kernel='rbf', probability=True,
                                     random_state=seed))])
        # PCA cannot ask for more components than the representation has
        # columns.  DCT is 198-wide, so 256 would fail every such fit and
        # GridSearchCV would quietly score it nan rather than erroring.
        comps = sorted({min(c, X.shape[1]) for c in (64, 128, 256)})
        grid = {'pca__n_components': comps,
                'clf__C': [1, 10, 100],
                'clf__gamma': ['scale', 0.01, 0.1, 0.3]}
    prob = np.zeros((len(y), 3))
    picks = []
    for k, (tr, te) in enumerate(splits):
        t0 = time.time()
        gs = GridSearchCV(pipe, grid, scoring='f1_macro', n_jobs=N_JOBS,
                          cv=StratifiedGroupKFold(3, shuffle=True,
                                                  random_state=seed))
        with parallel_backend("threading", n_jobs=N_JOBS):
            gs.fit(X[tr], y[tr], groups=g[tr])
        prob[te] = gs.best_estimator_.predict_proba(X[te])
        picks.append({a.split('__')[-1]: b for a, b in gs.best_params_.items()})
        print('    fold %d/%d  %.0fs  %s' % (k + 1, len(splits),
                                             time.time() - t0, picks[-1]),
              flush=True)
    srcs = np.unique(g)
    yt = np.array([y[g == s][0] for s in srcs])
    pv = np.array([prob[g == s].mean(0).argmax() for s in srcs])
    return f1_score(yt, pv, average='macro'), yt, pv, picks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, default=1)
    ap.add_argument('--clf', choices=['svc', 'lgbm'], default='svc')
    ap.add_argument('--drop-blank', type=float, default=0.0,
                    help='drop this percentile of lowest-ink crops; SHAP found'
                         ' the top components track blankness, and astrology'
                         ' has 3x literature-s blank rate, so this sizes that'
                         ' confound')
    ap.add_argument('--backbone', default=BACKBONE)
    ap.add_argument('--fuse', default=None,
                    help='second backbone to concatenate, block-wise L2')
    ap.add_argument('--skip-extract', action='store_true')
    args = ap.parse_args()
    os.makedirs(OUTDIR, exist_ok=True)

    print('data     : %s' % pipeline.DATA)
    bb = args.backbone
    print('backbone : %s%s   classifier: %s'
          % (bb, '+' + args.fuse if args.fuse else '', args.clf))
    spec = pipeline.load_spec(bb)
    xc = os.path.join(spec.FOLDER, 'Xcrop.npy')

    precomputed = getattr(spec, 'KIND', 'timm') == 'precomputed'
    if precomputed and not os.path.exists(xc):
        raise SystemExit('%s is precomputed - build it first, e.g. python dct.py' % bb)

    if not precomputed and not args.skip_extract and not os.path.exists(xc):
        t0 = time.time()
        print('\nextracting features (this is the long part)...', flush=True)
        pipeline.extract(spec, batch=16)
        pipeline.pool(spec)
        print('extraction done in %.2f h' % ((time.time() - t0) / 3600))

    X = l2(np.load(xc).astype(np.float64))
    tag = bb
    if args.fuse:
        s2 = pipeline.load_spec(args.fuse)
        X2 = l2(np.load(os.path.join(s2.FOLDER, 'Xcrop.npy')).astype(np.float64))
        assert len(X2) == len(X), 'fused backbones have different crop counts'
        # each block is already unit norm, so dividing by sqrt(2) keeps the
        # concatenation unit norm and stops the wider block from dominating
        # the RBF kernel by sheer dimension count
        X = np.hstack([X, X2]) / np.sqrt(2.0)
        tag = bb + '+' + args.fuse
        print('fused    : %s -> %s' % (args.fuse, X.shape))
    y, g, yc, gc, classes = pipeline.load_labels()

    if args.drop_blank > 0:
        ink = np.load(os.path.join(pipeline.DATA, 'ink.npy'))
        assert len(ink) == len(X), 'ink.npy does not match the crop count'
        thr = np.nanpercentile(ink, args.drop_blank)
        keep = np.nan_to_num(ink, nan=-1.0) >= thr
        before = len(np.unique(gc))
        X, yc, gc = X[keep], yc[keep], gc[keep]
        tag = tag + '_noblank%g' % args.drop_blank
        print('blank filter: ink >= %.4f  kept %d/%d crops, %d/%d manuscripts'
              % (thr, keep.sum(), len(keep), len(np.unique(gc)), before))
    print('\ncrop features %s   manuscripts %d   classes %s'
          % (X.shape, len(np.unique(gc)), classes))
    assert len(X) == len(yc) == len(gc), 'feature/label length mismatch'

    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.metrics import classification_report, confusion_matrix

    scores, lines = [], []
    for s in range(args.seeds):
        seed = SEED + s
        print('\n=== seed %d ===' % seed, flush=True)
        splits = list(StratifiedGroupKFold(
            5, shuffle=True, random_state=seed).split(X, yc, gc))
        f1, yt, pv, picks = nested_svc(X, yc, gc, splits, seed, args.clf)
        scores.append(f1)
        print('  macro-F1 (manuscript level): %.4f' % f1)
        if s == 0:
            lines.append(classification_report(yt, pv, target_names=classes,
                                               digits=3))
            lines.append('confusion (rows=true):\n%s'
                         % confusion_matrix(yt, pv))
            lines.append('chosen hyperparameters per fold:\n  %s'
                         % '\n  '.join(map(str, picks)))

    print('\n' + '=' * 62)
    print('MERGED DATASET  3 classes  %d manuscripts  chance 0.3333'
          % len(np.unique(gc)))
    print('=' * 62)
    if len(scores) == 1:
        print('nested macro-F1 : %.4f' % scores[0])
    else:
        print('nested macro-F1 : mean %.4f  sd %.4f  min %.4f  max %.4f  (n=%d)'
              % (np.mean(scores), np.std(scores), min(scores), max(scores),
                 len(scores)))
    print()
    for b in lines:
        print(b)

    out = os.path.join(OUTDIR, 'v3_nested_%s%s.txt'
                       % (tag.replace('+', '_'),
                          '' if args.clf == 'svc' else '_' + args.clf))
    with open(out, 'w', encoding='utf-8') as f:
        f.write('merged dataset, %d manuscripts, 3 classes\n'
                % len(np.unique(gc)))
        f.write('scores: %s\n\n' % ['%.4f' % v for v in scores])
        f.write('\n\n'.join(lines))
    print('\nwritten %s' % out)


if __name__ == '__main__':
    main()
