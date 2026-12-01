#!/usr/bin/env python3
"""Rebuild notebooks/DR_blindspots_FINAL.ipynb from src/dr_blindspots.py (py:percent format)."""
import ast, json, os, re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
lines = open(os.path.join(ROOT, 'src', 'dr_blindspots.py'), encoding='utf-8').read().split('\n')
cells, cur, kind = [], [], None


def flush():
    global cur, kind
    if kind is None:
        return
    body = '\n'.join(cur).strip('\n')
    if kind == 'markdown':
        cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': '\n'.join(re.sub(r'^# ?', '', l) for l in body.split('\n'))})
    else:
        cells.append({'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
                      'source': body.replace('# !pip', '!pip')})
    cur = []


for l in lines:
    if l.startswith('# %%'):
        flush()
        kind = 'markdown' if '[markdown]' in l else 'code'
        cur = ['# ' + l[4:].strip()] if kind == 'code' else []
    else:
        cur.append(l)
flush()
for c in cells:
    parts = c['source'].split('\n')
    c['source'] = [s + '\n' for s in parts[:-1]] + [parts[-1]]
    if c['cell_type'] == 'code':
        ast.parse('\n'.join('pass' if l.lstrip().startswith(('!', '%')) else l for l in ''.join(c['source']).split('\n')))
nb = {'cells': cells, 'metadata': {'accelerator': 'GPU', 'colab': {'gpu_type': 'T4', 'provenance': []},
      'kernelspec': {'display_name': 'Python 3', 'name': 'python3'}, 'language_info': {'name': 'python'}},
      'nbformat': 4, 'nbformat_minor': 5}
json.dump(nb, open(os.path.join(ROOT, 'notebooks', 'DR_blindspots_FINAL.ipynb'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print(len(cells), 'cells written')
