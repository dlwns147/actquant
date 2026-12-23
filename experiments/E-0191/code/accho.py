"""accho.py: correctness of the handovers of steps 14 / 16 (review 1223-2145 D2), same answer rule as acc191.py. Maths texts still open at t, writer P: right / wrong finished / unfinished when P goes on (its saved run) and when HX1017 goes on; difference, bootstrap by prompt"""
import json, os, sys, numpy as np
X = '/SSD/actquant_rloop/work/rloop/experiments'; sys.path[:0] = [X + '/E-0087/code', X + '/E-0074/code', X + '/E-0068/code']
import finalize87 as F
from transformers import AutoTokenizer
T = AutoTokenizer.from_pretrained('/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16'); G = json.load(open('../E-0191/specs/gold_math.json')); Z = {}
import re
def nz(x):
    x = re.sub(r'\\\\[dt]frac', r'\\frac', x) if False else x.replace('\\dfrac', '\\frac').replace('\\tfrac', '\\frac').replace('\\left', '').replace('\\right', '').replace('\\,', '').replace('\\!', '').replace('\\%', '').replace('%', '').replace('^\\circ', '').replace('^{\\circ}', '')
    x = re.sub(r'\\(?:text|mathrm|textbf|mathbf|boxed)\s*\{([^{}]*)\}', r'\1', x); x = re.sub(r'\\boxed\{(.*)\}', r'\1', x); x = re.sub(r'(?<=\d),(?=\d{3})', '', x); return re.sub(r'[\s$*]|\\\[|\\\]|\\\(|\\\)', '', x).rstrip('.').strip()
def right(t, gold):
    t = t[-600:].replace('<|im_end|>', ''); c = re.findall(r'\$\$(.+?)\$\$|\$(.+?)\$|\*\*(.+?)\*\*|\\\[(.+?)\\\]', t, re.S); c = [y for x in c for y in x if y][-8:] + re.findall(r'-?\d+(?:\.\d+)?', t)[-3:] + [t.strip().split('\n')[-1]]; g = nz(gold)
    return any(g == q or g == q.split('=')[-1] for q in map(nz, c))

import glob
E = '/SSD/actquant_rloop/E-0191/out/'; C = X + '/E-0191/calls/'; own = {}; ho = {}
def cls(r): cap = not r['stopped']; ok = not cap and right(T.decode(r['gen'], skip_special_tokens=False).split('</think>')[-1], G[r['meta']['item']]); return (100. * ok, 100. * (not cap and not ok), 100. * cap)
for P, n in (('DB7', 'DBR'), ('W5S', 'W5S'), ('HX1017', 'RSR')):
    for k in (0, 1):
        for r in map(json.loads, open(f'out/d/{n}_{k}.jsonl')):
            if r['meta']['item'] in G: own[P, k, r['group']] = cls(r)
for f in sorted(glob.glob(E + 'ho_first/ho_[0-9]*.jsonl') + glob.glob(C + 'ho_out/h[oq]_*.jsonl')):
    for r in map(json.loads, open(f)):
        if r['meta']['item'] in G: m = r['meta']; ho[m['P'], m['t'], m['k'], r['group']] = cls(r)
rng = np.random.default_rng(0); o = {}; N = ('right', 'wrong', 'unfinished')
for P in ('HX1017', 'DB7', 'W5S'):
    for t in (512, 2048, 4096, 6144, 10240, 13312):
        R = [(g, own[P, k, g], v) for (q, u, k, g), v in ho.items() if q == P and u == t]
        if not R: continue
        L = sorted({x[0] for x in R}); a = np.array([[sum(np.array(x[i]) for x in R if x[0] == g) for i in (1, 2)] for g in L]); n = np.array([sum(x[0] == g for x in R) for g in L], float); B = rng.integers(0, len(L), (10000, len(L))); d = a[:, 1] - a[:, 0]; b = d[B].sum(1) / n[B].sum(1)[:, None]; m = a.sum(0) / n.sum()
        o[f'{P} {t}'] = dict(texts=int(n.sum()), own=dict(zip(N, m[0].round(1).tolist())), HX=dict(zip(N, m[1].round(1).tolist())), diff={q: [round(float(m[1][i] - m[0][i]), 1), *np.percentile(b[:, i], (2.5, 97.5)).round(1).tolist()] for i, q in enumerate(N)}); print(P, t, o[f'{P} {t}'], flush=True)
json.dump(o, open('/SSD/actquant_rloop/E-0191/results/accho.json', 'w'), indent=1)
