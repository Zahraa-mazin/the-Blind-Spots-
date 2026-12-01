#!/usr/bin/env python3
"""Holm correction for the paired comparisons against plain cross-entropy.

Needs no data and no GPU. The shipped tables (results/tables/diff_vs_ce_*.csv) hold, for every remedy, adaptation
mode and test set, the paired difference to plain CE with its 95% bootstrap interval. A standard error is taken
from the interval width, SE = (upper - lower) / (2 * 1.96), and a two-sided normal-approximation p-value from
d / SE. The p-values are therefore approximate (intervals are rounded to three decimals and bootstrap intervals
need not be symmetric); they are meant as a multiplicity sanity check, not as exact tests.

Families: (a) severe-grade sensitivity, 30 comparisons (5 remedies x 3 modes x 2 test sets);
          (b) the three primary endpoints together (sensitivity, specificity, AUC), 90 comparisons.
Run:  python scripts/multiplicity_check.py
"""
import os
import re
import sys
from math import erf, sqrt

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T = os.path.join(ROOT, 'results', 'tables')
num = re.compile(r'[-+]?\d+\.\d+')
Phi = lambda z: 0.5 * (1 + erf(z / sqrt(2)))


def holm(p):
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(run, 1.0)
    return adj


rows = []
for ds in ('aptos_test', 'idrid'):
    d = pd.read_csv(os.path.join(T, f'diff_vs_ce_{ds}.csv'))
    for _, r in d.iterrows():
        for k in ('sens_severe', 'spec_severe', 'auc_severe'):
            m, lo, hi = [float(x) for x in num.findall(r[k])]
            se = (hi - lo) / (2 * 1.96)
            p = 2 * (1 - Phi(abs(m / se))) if se > 0 else 1.0
            rows.append(dict(dataset=ds, adaptation=r['adaptation'], method=r['method'], metric=k, diff=m, lo=lo, hi=hi,
                             p_approx=p, interval_excludes_0=bool(lo > 0 or hi < 0)))
df = pd.DataFrame(rows)

out = []
for name, sub in (('sensitivity (30 comparisons)', df[df.metric == 'sens_severe']), ('sensitivity + specificity + AUC (90 comparisons)', df)):
    sub = sub.copy()
    sub['p_holm'] = holm(sub['p_approx'].to_numpy())
    n_int = int(sub.interval_excludes_0.sum())
    n_holm = int((sub.p_holm < 0.05).sum())
    lost = sub[sub.interval_excludes_0 & (sub.p_holm >= 0.05)]
    print(f'{name}: interval excludes 0 in {n_int}; Holm-adjusted p < 0.05 in {n_holm}')
    for _, r in lost.iterrows():
        print(f"   loses significance: {r.dataset} / {r.adaptation} / {r.method} / {r.metric}: diff {r['diff']:+.3f}, adjusted p = {r.p_holm:.3f}")
    out.append(sub)
pd.concat(out, keys=['sens_family', 'primary_family']).to_csv(os.path.join(T, 'holm_check.csv'))
print('wrote results/tables/holm_check.csv')
sys.exit(0)
