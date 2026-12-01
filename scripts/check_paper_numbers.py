#!/usr/bin/env python3
"""Check the numbers quoted in the manuscript against the shipped result tables.

Needs no data and no GPU: it only reads ``results/tables`` and ``results/split_idx.npz``.
Run:  python scripts/check_paper_numbers.py
"""
import hashlib, json, os, re, sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T = os.path.join(ROOT, 'results', 'tables')
num = lambda s: float(re.match(r'\s*([-+]?\d+\.\d+)', str(s)).group(1))
sig = lambda s: str(s).rstrip().endswith('*')

main = {ds: pd.read_csv(f'{T}/main_{ds}.csv').set_index(['adaptation', 'method']) for ds in ('aptos_test', 'idrid')}
diff = {ds: pd.read_csv(f'{T}/diff_vs_ce_{ds}.csv').set_index(['adaptation', 'method']) for ds in ('aptos_test', 'idrid')}
inter = {ds: pd.read_csv(f'{T}/interaction_{ds}.csv').set_index(['method', 'contrast']) for ds in ('aptos_test', 'idrid')}
grade = {ds: pd.read_csv(f'{T}/recall_by_grade_{ds}.csv').set_index(['adaptation', 'method']) for ds in ('aptos_test', 'idrid')}
MODES = ['linear', 'lora', 'full']
REM = ['weighted', 'focal', 'balanced_softmax', 'ce+posthoc(tau=1)', 'ce+posthoc(val-tuned)']
fails = []


def check(name, got, want, tol=5e-4):
    ok = (got == want) if isinstance(want, (bool, str, int, list, tuple)) and not isinstance(want, float) else abs(got - want) <= tol
    print(('ok   ' if ok else 'FAIL ') + f'{name}: {got} (paper: {want})')
    if not ok:
        fails.append(name)


# run tag = md5(config without seeds)[:8] - md5(split indices)[:8]
cfg = dict(model='vit_small_patch14_dinov2.lvd142m', img=224, seeds=[0, 1, 2], lora_r=8, lora_alpha=16, lora_epochs=10,
           full_epochs=8, bs=64, lr_head=1e-3, lr_lora=3e-4, lr_full=2e-5, wd=0.01, lp_steps=1500, lp_lr=1e-3,
           lp_eval_every=100, focal_gamma=2.0, split_seed=42, dup_cos_thr=0.99)
sp = np.load(os.path.join(ROOT, 'results', 'split_idx.npz'))
tag = (hashlib.md5(json.dumps({k: v for k, v in cfg.items() if k != 'seeds'}, sort_keys=True).encode()).hexdigest()[:8] + '-'
       + hashlib.md5(np.concatenate([sp['tr'], sp['va'], sp['te']]).tobytes()).hexdigest()[:8])
check('run tag', tag, '7b3fd7c3-75348ee6')
check('split sizes (train, val, test)', [len(sp['tr']), len(sp['va']), len(sp['te'])], [2562, 366, 734])
cd = pd.read_csv(f'{T}/table1_class_distribution.csv', index_col=0)
check('severe share train/val/test/IDRiD', cd.loc['severe share (3-4)'].tolist(), ['13.3%', '15.0%', '12.5%', '30.0%'])
dup = json.load(open(f'{T}/near_duplicates.json'))
check('near-duplicate pairs/groups/images/conflicts',
      [dup['pairs'], dup['groups_with_duplicates'], dup['images_in_duplicate_groups'], dup['groups_with_conflicting_labels']],
      [148, 131, 270, 37])

# Table 1 (images per grade and split) and the severe counts
cnt = cd.iloc[:5].astype(int)
check('Table 1 totals (train, val, test, IDRiD)', cnt.sum().tolist(), [2562, 366, 734, 516])
check('Table 1 severe counts (grades 3-4)', cnt.iloc[3:].sum().tolist(), [341, 55, 92, 155])

# Table 2 (plain cross-entropy)
T1 = {('aptos_test', 'linear'): (0.533, 0.961, 0.919, 0.584, 0.22, 0.40), ('aptos_test', 'lora'): (0.605, 0.974, 0.941, 0.675, 0.40, 0.50),
      ('aptos_test', 'full'): (0.612, 0.978, 0.946, 0.709, 0.38, 0.60), ('idrid', 'linear'): (0.447, 0.887, 0.816, 0.339, 0.21, 0.26),
      ('idrid', 'lora'): (0.381, 0.954, 0.859, 0.329, 0.13, 0.21), ('idrid', 'full'): (0.292, 0.977, 0.859, 0.357, 0.12, 0.16)}
for (ds, m), want in T1.items():
    r = main[ds].loc[(m, 'ce')]; g = grade[ds].loc[(m, 'ce')]
    got = (num(r.sens_severe), num(r.spec_severe), num(r.auc_severe), num(r.macro_f1), float(g['grade 3']), float(g['grade 4']))
    check(f'Table 2 {ds}/{m}', list(got), list(want))

# Section 4.2 / Table 3: ranges over the five remedies
for ds, lo, hi in (('aptos_test', 0.069, 0.232), ('idrid', 0.045, 0.284)):
    gains = [num(diff[ds].loc[(m, r)].sens_severe) for m in MODES for r in REM if sig(diff[ds].loc[(m, r)].sens_severe)
             and num(diff[ds].loc[(m, r)].sens_severe) > 0]
    check(f'{ds}: smallest and largest significant sensitivity gain', [min(gains), max(gains)], [lo, hi])
allc = [(ds, m, r) for ds in diff for m in MODES for r in REM]
check('comparisons that raise severe sensitivity with an interval excluding zero',
      sum(sig(diff[d].loc[(m, r)].sens_severe) and num(diff[d].loc[(m, r)].sens_severe) > 0 for d, m, r in allc), 27)
check('comparisons in which specificity falls', sum(num(diff[d].loc[(m, r)].spec_severe) < 0 for d, m, r in allc), 29)
check('only significant sensitivity decrease = focal, linear, IDRiD',
      [(d, m, r) for d, m, r in allc if sig(diff[d].loc[(m, r)].sens_severe) and num(diff[d].loc[(m, r)].sens_severe) < 0],
      [('idrid', 'linear', 'focal')])
for ds in diff:
    check(f'{ds}: tau = 1 has the largest sensitivity gain and specificity loss in every mode',
          all(max(REM, key=lambda r: num(diff[ds].loc[(m, r)].sens_severe)) == 'ce+posthoc(tau=1)'
              and min(REM, key=lambda r: num(diff[ds].loc[(m, r)].spec_severe)) == 'ce+posthoc(tau=1)' for m in MODES), True)
check('largest |AUC change| in-domain / external',
      [max(abs(num(diff[ds].loc[(m, r)].auc_severe)) for m in MODES for r in REM) for ds in ('aptos_test', 'idrid')], [0.007, 0.017])
r = main['idrid'].loc[('linear', 'ce+posthoc(tau=1)')]
check('best external sensitivity (linear, tau = 1) and its specificity', [num(r.sens_severe), num(r.spec_severe)], [0.662, 0.768])
check('no remedy exceeds 0.67 externally', max(num(v) for v in main['idrid'].sens_severe) < 0.67, True)
check('macro-F1: no significant improvement anywhere',
      sum(sig(diff[d].loc[(m, r)].macro_f1) and num(diff[d].loc[(m, r)].macro_f1) > 0 for d, m, r in allc), 0)
check('macro-F1: significant in-domain decreases',
      sum(sig(diff['aptos_test'].loc[(m, r)].macro_f1) and num(diff['aptos_test'].loc[(m, r)].macro_f1) < 0 for m in MODES for r in REM), 6)
check('focal loss changes severe sensitivity least (settings out of six)',
      sum(min(REM, key=lambda r: abs(num(diff[d].loc[(m, r)].sens_severe))) == 'focal' for d in diff for m in MODES), 5)

# Section 4.2: Holm correction (scripts/multiplicity_check.py writes results/tables/holm_check.csv)
H = pd.read_csv(f'{T}/holm_check.csv', index_col=[0, 1])
hs, hp = H.loc['sens_family'], H.loc['primary_family']
check('Holm, sensitivity family: comparisons / intervals excluding zero / adjusted p < 0.05',
      [len(hs), int(hs.interval_excludes_0.sum()), int((hs.p_holm < 0.05).sum())], [30, 28, 27])
lost = hs[hs.interval_excludes_0 & (hs.p_holm >= 0.05)]
check('Holm: the only sensitivity result that loses significance is the focal decrease on IDRiD (linear)',
      [(r.dataset, r.adaptation, r.method) for r in lost.itertuples()], [('idrid', 'linear', 'focal')])
check('Holm: its adjusted p-value', round(float(lost.p_holm.iloc[0]), 2), 0.07, tol=0.005)
check('Holm, three primary endpoints: comparisons / intervals excluding zero / adjusted p < 0.05',
      [len(hp), int(hp.interval_excludes_0.sum()), int((hp.p_holm < 0.05).sum())], [90, 61, 57])

# Section 3.4: seed-to-seed variability (sd over the three seeds, from all_estimates_long.csv)
E = pd.read_csv(f'{T}/all_estimates_long.csv')
sd = lambda ds, m: E[(E.dataset == ds) & (E.metric == m)].sd
check('seed SD of AUC / specificity: maximum over both test sets',
      [round(max(sd(ds, 'auc_severe').max() for ds in ('aptos_test', 'idrid')), 3), round(max(sd(ds, 'spec_severe').max() for ds in ('aptos_test', 'idrid')), 3)],
      [0.009, 0.036])
check('seed SD of severe sensitivity: median in-domain / IDRiD, maximum in-domain / IDRiD',
      [round(sd('aptos_test', 'sens_severe').median(), 3), round(sd('idrid', 'sens_severe').median(), 3),
       round(sd('aptos_test', 'sens_severe').max(), 3), round(sd('idrid', 'sens_severe').max(), 3)], [0.028, 0.053, 0.099, 0.132])
check('combinations of method and adaptation mode per test set', int(len(sd('idrid', 'sens_severe'))), 18)

# Section 4.4: difference of gains between modes
I = inter['aptos_test']
check('in-domain gain(linear) - gain(full), weighted', num(I.loc[('weighted', 'gain(linear) - gain(full)')].sens_severe), 0.116)
check('in-domain gain(linear) - gain(full), balanced softmax', num(I.loc[('balanced_softmax', 'gain(linear) - gain(full)')].sens_severe), 0.127)
J = inter['idrid']
check('IDRiD gain(lora) - gain(full), weighted / balanced softmax',
      [num(J.loc[(r, 'gain(lora) - gain(full)')].sens_severe) for r in ('weighted', 'balanced_softmax')], [0.073, 0.110])
check('IDRiD gain(linear) - gain(full), weighted / balanced softmax',
      [num(J.loc[(r, 'gain(linear) - gain(full)')].sens_severe) for r in ('weighted', 'balanced_softmax')], [0.067, 0.062])
check('tau = 1: no significant difference of sensitivity gains between modes',
      sum(sig(inter[d].loc[('ce+posthoc(tau=1)', c)].sens_severe) for d in inter
          for c in ('gain(lora) - gain(full)', 'gain(linear) - gain(full)', 'gain(linear) - gain(lora)')), 0)

# Section 4.5 / Table 4: referable DR
T3 = {'ce': (0.889, 0.910, 0.931, 0.696, 0.686, 0.716), 'weighted': (0.836, 0.872, 0.780, 0.692, 0.631, 0.654),
      'focal': (0.891, 0.871, 0.917, 0.699, 0.649, 0.737), 'balanced_softmax': (0.840, 0.894, 0.803, 0.669, 0.647, 0.623),
      'ce+posthoc(tau=1)': (0.838, 0.849, 0.851, 0.680, 0.625, 0.646), 'ce+posthoc(val-tuned)': (0.879, 0.881, 0.903, 0.683, 0.655, 0.684)}
for r, want in T3.items():
    check(f'Table 4 {r}', [num(main[ds].loc[(m, r)].sens_ref) for ds in ('aptos_test', 'idrid') for m in MODES], list(want))
g = grade['aptos_test']
check('in-domain full: grade 2 recall CE -> weighted, grade 1 recall CE -> weighted',
      [float(g.loc[('full', 'ce')]['grade 2']), float(g.loc[('full', 'weighted')]['grade 2']),
       float(g.loc[('full', 'ce')]['grade 1']), float(g.loc[('full', 'weighted')]['grade 1'])], [0.86, 0.59, 0.60, 0.83])
ece = {ds: [float(v) for v in main[ds].ece] for ds in main}
check('ECE range in-domain / external', [min(ece['aptos_test']), max(ece['aptos_test']), min(ece['idrid']), max(ece['idrid'])],
      [0.025, 0.123, 0.118, 0.351])

# Section 4.6: validation-tuned tau
vt = [num(diff['idrid'].loc[(m, 'ce+posthoc(val-tuned)')].sens_severe) for m in MODES]
check('IDRiD gain of the validation-tuned tau (linear, LoRA, full)', vt, [0.045, 0.131, 0.103])
check('external severe sensitivity with the validation-tuned tau: min, max',
      [min(num(main['idrid'].loc[(m, 'ce+posthoc(val-tuned)')].sens_severe) for m in MODES),
       max(num(main['idrid'].loc[(m, 'ce+posthoc(val-tuned)')].sens_severe) for m in MODES)], [0.396, 0.512])

print('\n' + ('ALL CHECKS PASSED' if not fails else f'{len(fails)} CHECK(S) FAILED: {fails}'))
sys.exit(1 if fails else 0)
