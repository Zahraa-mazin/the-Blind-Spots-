#!/usr/bin/env python3
"""Verify that src/dr_engine.py is the same code as section 2 of the notebook source, and that
notebooks/DR_blindspots_FINAL.ipynb holds the same code as src/dr_blindspots.py."""
import json, os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src = open(os.path.join(ROOT, 'src', 'dr_blindspots.py'), encoding='utf-8').read()
block = re.search(r'<<ENGINE-START>>\n(.*?)# <<ENGINE-END>>', src, re.S).group(1)
eng = open(os.path.join(ROOT, 'src', 'dr_engine.py'), encoding='utf-8').read()
copy = eng.split('# --- verbatim copy starts ---\n')[1].split('# --- verbatim copy ends ---')[0]
ok1 = copy == block
nb = json.load(open(os.path.join(ROOT, 'notebooks', 'DR_blindspots_FINAL.ipynb'), encoding='utf-8'))
norm = lambda s: [l.rstrip() for l in s.split('\n') if l.strip() and not l.lstrip().startswith(('# %%', '!pip', '# !pip'))]
nb_code = norm('\n'.join(''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code'))
py_code = norm(re.sub(r'# %% \[markdown\]\n(?:#.*\n)+', '', src))
nb_code = [l for l in nb_code if not re.match(r'# \d+\. ', l) and l != '# 0. Install']
ok2 = nb_code == py_code
print('engine copy identical to notebook section 2:', ok1)
print('notebook code identical to src/dr_blindspots.py:', ok2, f'({len(nb_code)} vs {len(py_code)} code lines)')
sys.exit(0 if ok1 and ok2 else 1)
