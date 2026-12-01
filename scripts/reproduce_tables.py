#!/usr/bin/env python3
"""Recompute every results table from the saved model outputs (no GPU, no images).

The published run saved the logits of every trained model for the APTOS validation
split, the APTOS test split and IDRiD (``results/logits``), and the split indices
(``results/split_idx.npz``). The labels are not redistributed here; they are read
from the two public label files:

  --aptos-csv   train.csv of the Kaggle competition "APTOS 2019 Blindness Detection"
  --idrid-dir   folder that holds the two IDRiD "Disease Grading" label CSV files
                (a. IDRiD_Disease Grading_Training Labels.csv, b. ..._Testing Labels.csv)

The script then repeats sections 6 and 7 of the notebook with the same engine code
(``src/dr_engine.py``), the same bootstrap seeds and the same number of resamples,
writes the tables to --out, and compares them with the shipped tables in
``results/tables``.

Example:
  python scripts/reproduce_tables.py --aptos-csv data/aptos/train.csv --idrid-dir data/idrid
"""
import argparse, glob, hashlib, itertools, json, os, re, sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from dr_engine import (adjust, diff_ci, ece_np, make_boot_weights, score_ge,  # noqa: E402
                       summarize, tune_tau, auc_pair_matrix, auc_boot)

C = 5
SEEDS = [0, 1, 2]
ADAPTS = ['linear', 'lora', 'full']
REMEDIES = ['ce', 'weighted', 'focal', 'balanced_softmax']
POSTHOC = ['ce+posthoc(tau=1)', 'ce+posthoc(val-tuned)']
METHODS = REMEDIES + POSTHOC
PRIMARY = ['sens_severe', 'spec_severe', 'auc_severe']
DIFF_METRICS = ['sens_severe', 'spec_severe', 'auc_severe', 'macro_f1', 'qwk']
BOOT_SEED = {'aptos_test': 11, 'idrid': 12}       # as in the notebook


def load_aptos_labels(path):
    df = pd.read_csv(path)
    assert {'id_code', 'diagnosis'} <= set(df.columns), 'expected the Kaggle train.csv (id_code, diagnosis)'
    return df['diagnosis'].to_numpy(np.int64)


def idrid_label_frames(folder):
    frames = []
    for f in sorted(glob.glob(os.path.join(folder, '**', '*.csv'), recursive=True)):
        if 'label' in os.path.basename(f).lower():
            d = pd.read_csv(f)
            d = d.loc[:, ~d.columns.str.contains('Unnamed')]
            gcol = [c for c in d.columns if 'grade' in c.lower() and 'retino' in c.lower()][0]
            frames.append(pd.DataFrame({'name': d.iloc[:, 0].astype(str).str.strip(), 'grade': d[gcol]}).dropna())
    assert frames, f'no IDRiD label CSV found under {folder}'
    return frames


def pick_idrid_order(frames, ref_logits):
    """The notebook concatenated the label files in the order the file system listed them,
    which is not recorded. The right order is the one under which the saved IDRiD logits
    rank severe images above the others; a wrong order gives an AUC near 0.5."""
    best = None
    for perm in itertools.permutations(range(len(frames))):
        y = pd.concat([frames[i] for i in perm])['grade'].to_numpy(np.int64)
        if len(y) != len(ref_logits):
            continue
        yp = y >= 3
        auc = float(auc_boot(auc_pair_matrix(score_ge(ref_logits, 3), yp), yp, np.ones((1, len(y)), np.float32))[0])
        if best is None or auc > best[0]:
            best = (auc, perm, y)
    assert best is not None, 'the IDRiD label files do not hold 516 images in total'
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--aptos-csv', required=True)
    ap.add_argument('--idrid-dir', required=True)
    ap.add_argument('--results', default=os.path.join(ROOT, 'results'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'reproduced'))
    ap.add_argument('--n-boot', type=int, default=2000)
    ap.add_argument('--no-check', action='store_true', help='skip the comparison with the shipped tables')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    sp = np.load(os.path.join(a.results, 'split_idx.npz'))
    tr, va, te = sp['tr'], sp['va'], sp['te']
    yA = load_aptos_labels(a.aptos_csv)
    assert len(yA) == len(tr) + len(va) + len(te), f'APTOS: {len(yA)} labels, split holds {len(tr) + len(va) + len(te)}'
    yv, yt = yA[va], yA[te]
    cnt = np.bincount(yA[tr], minlength=C).astype(np.float64)
    log_prior = np.log(cnt / cnt.sum())
    print('split hash:', hashlib.md5(np.concatenate([tr, va, te]).tobytes()).hexdigest()[:8],
          '| train counts per grade:', cnt.astype(int).tolist())
    shipped = pd.read_csv(os.path.join(a.results, 'tables', 'table1_class_distribution.csv'), index_col=0).iloc[:C]
    if cnt.astype(int).tolist() != shipped['train'].astype(int).tolist():
        print('WARNING: the class counts of the training split differ from results/tables/table1_class_distribution.csv;',
              'this is not the label file (or row order) of the published run.')

    def load(adapt, remedy, seed):
        return np.load(os.path.join(a.results, 'logits', f'{adapt}_{remedy}_s{seed}.npz'))

    auc, perm, yI = pick_idrid_order(idrid_label_frames(a.idrid_dir), load('linear', 'ce', 0)['idrid'])
    print(f'IDRiD label-file order {perm}: severe AUC of linear/ce/seed 0 = {auc:.3f}')
    if np.bincount(yI, minlength=C).tolist() != shipped['idrid_external'].astype(int).tolist():
        print('WARNING: the IDRiD class counts differ from results/tables/table1_class_distribution.csv.')

    # ---- section 6 of the notebook
    LOG, TAUS = {}, {}
    for adapt in ADAPTS:
        for r in REMEDIES:
            D = {'val': [], 'test': [], 'idrid': []}
            for s in SEEDS:
                z = load(adapt, r, s)
                for k in D:
                    D[k].append(z[k])
            LOG[(adapt, r)] = D
        ce = LOG[(adapt, 'ce')]
        LOG[(adapt, 'ce+posthoc(tau=1)')] = {k: [adjust(z, log_prior, 1.0) for z in ce[k]] for k in ce}
        TAUS[adapt] = [tune_tau(zv, yv, log_prior) for zv in ce['val']]
        LOG[(adapt, 'ce+posthoc(val-tuned)')] = {k: [adjust(z, log_prior, t) for z, t in zip(ce[k], TAUS[adapt])] for k in ce}

    DS = {'aptos_test': (yt, 'test'), 'idrid': (yI, 'idrid')}
    BW = {ds: make_boot_weights(len(y), a.n_boot, BOOT_SEED[ds]) for ds, (y, _) in DS.items()}
    RES, ECE = {}, {}
    for ds, (y, key) in DS.items():
        for (adapt, method), D in LOG.items():
            rows, boot = summarize(D[key], y, BW[ds])
            RES[(ds, adapt, method)] = (rows, boot)
            ECE[(ds, adapt, method)] = float(np.mean([ece_np(z, y) for z in D[key]]))
    ORDER = [(ad, m) for ad in ADAPTS for m in METHODS]
    f3 = lambda r: f"{r['mean']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}]"

    # ---- section 7 of the notebook
    def main_table(ds):
        recs = []
        for adapt, m in ORDER:
            rows = RES[(ds, adapt, m)][0]
            d = {'adaptation': adapt, 'method': m}
            d.update({k: f3(rows[k]) for k in PRIMARY + ['macro_f1', 'qwk', 'sens_ref', 'spec_ref', 'auc_ref', 'min_recall']})
            d['acc'] = f"{rows['acc']['mean']:.3f}"
            d['ece'] = f"{ECE[(ds, adapt, m)]:.3f}"
            recs.append(d)
        return pd.DataFrame(recs)

    def diff_table(ds):
        recs = []
        for adapt, m in ORDER:
            if m == 'ce':
                continue
            r1, b1 = RES[(ds, adapt, m)]; r0, b0 = RES[(ds, adapt, 'ce')]
            d = {'adaptation': adapt, 'method': m}
            for k in DIFF_METRICS:
                dm, lo, hi = diff_ci(r1[k]['mean'], b1[k], r0[k]['mean'], b0[k])
                d[k] = f"{dm:+.3f} [{lo:+.3f}, {hi:+.3f}]" + (' *' if lo > 0 or hi < 0 else '')
            recs.append(d)
        return pd.DataFrame(recs)

    def interaction_table(ds):
        recs = []
        for m in METHODS:
            if m == 'ce':
                continue
            for x, y_ in (('lora', 'full'), ('linear', 'full'), ('linear', 'lora')):
                d = {'method': m, 'contrast': f'gain({x}) - gain({y_})'}
                for k in PRIMARY:
                    ga = RES[(ds, x, m)][1][k] - RES[(ds, x, 'ce')][1][k]
                    gb = RES[(ds, y_, m)][1][k] - RES[(ds, y_, 'ce')][1][k]
                    pa = RES[(ds, x, m)][0][k]['mean'] - RES[(ds, x, 'ce')][0][k]['mean']
                    pb = RES[(ds, y_, m)][0][k]['mean'] - RES[(ds, y_, 'ce')][0][k]['mean']
                    dm, lo, hi = diff_ci(pa, ga, pb, gb)
                    d[k] = f"{dm:+.3f} [{lo:+.3f}, {hi:+.3f}]" + (' *' if lo > 0 or hi < 0 else '')
                recs.append(d)
        return pd.DataFrame(recs)

    def grade_table(ds):
        recs = []
        for adapt, m in ORDER:
            rows = RES[(ds, adapt, m)][0]
            recs.append({'adaptation': adapt, 'method': m,
                         **{f'grade {g}': f"{rows[f'recall_g{g}']['mean']:.2f}" for g in range(C)}})
        return pd.DataFrame(recs)

    TBL = {}
    for ds in DS:
        TBL[f'main_{ds}'] = main_table(ds)
        TBL[f'diff_vs_ce_{ds}'] = diff_table(ds)
        TBL[f'interaction_{ds}'] = interaction_table(ds)
        TBL[f'recall_by_grade_{ds}'] = grade_table(ds)
    for k, t in TBL.items():
        t.to_csv(os.path.join(a.out, f'{k}.csv'), index=False)
    json.dump({ad: v for ad, v in TAUS.items()}, open(os.path.join(a.out, 'val_tuned_tau.json'), 'w'), indent=1)
    print('validation-tuned tau per seed:', TAUS)
    print('tables written to', a.out)

    if a.no_check:
        return 0
    # ---- compare every number with the shipped tables
    num = re.compile(r'[-+]?\d+\.\d+')
    worst, cells, flags = 0.0, 0, 0
    for k, t in TBL.items():
        ref = pd.read_csv(os.path.join(a.results, 'tables', f'{k}.csv'))
        assert ref.shape == t.shape, f'{k}: shape {t.shape} != shipped {ref.shape}'
        for col in t.columns:
            for new, old in zip(t[col].astype(str), ref[col].astype(str)):
                vn, vo = [float(v) for v in num.findall(new)], [float(v) for v in num.findall(old)]
                if not vn and not vo:
                    assert new == old, f'{k}/{col}: {new!r} != {old!r}'
                    continue
                assert len(vn) == len(vo), f'{k}/{col}: {new!r} vs {old!r}'
                worst = max([worst] + [abs(p - q) for p, q in zip(vn, vo)])
                flags += new.endswith('*') != old.endswith('*')
                cells += 1
    print(f'compared {cells} cells with results/tables: largest absolute difference {worst:.4f}; '
          f'{flags} significance flags differ')
    ok = worst <= 0.002 and flags == 0
    print('REPRODUCED' if ok else 'MISMATCH (check that the label files are the original ones)')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
