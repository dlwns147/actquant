"""acc191.py K: step 8 correctness. 160 non-benchmark maths prompts (gold = E-0191 specs/gold_math.json, DeepScaleR answers), the prompts do not ask for a box, so an answer counts as right when the gold, normalised, is one of the last formulas / bold parts / numbers of the final answer (its last 600 characters) or the right side of one. Same rule for every arm. Per arm: finished right, finished wrong, unfinished, %. container, cwd D/E-0190; -> ../E-0191/results/acc_K.json + per-prompt npz"""
import json, os, sys, numpy as np
X = '/SSD/actquant_rloop/work/rloop/experiments'; sys.path[:0] = [X + '/E-0087/code', X + '/E-0074/code', X + '/E-0068/code']
import finalize87 as F
from transformers import AutoTokenizer
T = AutoTokenizer.from_pretrained('/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16'); G = json.load(open('../E-0191/specs/gold_math.json')); K = [int(k) for k in sys.argv[1].split(',')]; Z = {}
import re
def nz(x):
    x = re.sub(r'\\\\[dt]frac', r'\\frac', x) if False else x.replace('\\dfrac', '\\frac').replace('\\tfrac', '\\frac').replace('\\left', '').replace('\\right', '').replace('\\,', '').replace('\\!', '').replace('\\%', '').replace('%', '').replace('^\\circ', '').replace('^{\\circ}', '')
    x = re.sub(r'\\(?:text|mathrm|textbf|mathbf|boxed)\s*\{([^{}]*)\}', r'\1', x); x = re.sub(r'\\boxed\{(.*)\}', r'\1', x); x = re.sub(r'(?<=\d),(?=\d{3})', '', x); return re.sub(r'[\s$*]|\\\[|\\\]|\\\(|\\\)', '', x).rstrip('.').strip()
def right(t, gold):
    t = t[-600:].replace('<|im_end|>', ''); c = re.findall(r'\$\$(.+?)\$\$|\$(.+?)\$|\*\*(.+?)\*\*|\\\[(.+?)\\\]', t, re.S); c = [y for x in c for y in x if y][-8:] + re.findall(r'-?\d+(?:\.\d+)?', t)[-3:] + [t.strip().split('\n')[-1]]; g = nz(gold)
    return any(g == q or g == q.split('=')[-1] for q in map(nz, c))
for a in ('EE', 'RSR', 'DBR', 'W5S', 'HG7', 'W5E', 'GH', 'GD', 'GW', 'GG', 'GE', 'Hw', 'Hd', 'Hb', 'LH', 'LD', 'LW', 'LE', 'LG'):
    v = {}
    for k in K:
        f = f'out/d/{a}_{k}.jsonl' if a in ('EE', 'RSR', 'DBR', 'W5S', 'HG7', 'W5E') else f'../E-0191/out/f/f{a}_{k}.jsonl'
        if not os.path.exists(f): continue
        for r in map(json.loads, open(f)):
            if r['meta']['item'] not in G: continue
            cap = not r['stopped']; ok = not cap and right(T.decode(r['gen'], skip_special_tokens=False).split('</think>')[-1], G[r['meta']['item']]); v.setdefault(r['group'], []).append((100. * ok, 100. * (not cap and not ok), 100. * cap))
    if v: Z[a] = np.array([np.mean(v[t], 0) for t in sorted(v)]); assert len(Z[a]) == 160; print(a, 'seeds', len(next(iter(v.values()))), dict(zip(('right', 'wrong_finished', 'unfinished'), Z[a].mean(0).round(1).tolist())), flush=True)
B = np.random.default_rng(0).integers(0, 160, (10000, 160)); ci = lambda d: [round(float(x), 2) for x in (d.mean(), *np.percentile(d[B].mean(1), (2.5, 97.5)))]; o = {}
for a, b in (('RSR', 'DBR'), ('RSR', 'W5S'), ('GH', 'GD'), ('GH', 'GW'), ('GH', 'EE'), ('GH', 'Hw'), ('GH', 'Hd'), ('GH', 'Hb'), ('GG', 'GE'), ('RSR', 'EE'), ('LH', 'LD'), ('LH', 'LW'), ('LE', 'LW'), ('LG', 'LE')):
    if a in Z and b in Z: o[f'{a} - {b}'] = dict(right=ci(Z[a][:, 0] - Z[b][:, 0]), wrong_finished=ci(Z[a][:, 1] - Z[b][:, 1]), unfinished=ci(Z[a][:, 2] - Z[b][:, 2])); print(a, '-', b, o[f'{a} - {b}'])
json.dump(o, open(f"../E-0191/results/acc_{sys.argv[1].replace(',', '')}.json", 'w'), indent=1)
