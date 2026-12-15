"""E-0126 p11 analysis (run on gs15 in aqrl_main with the env128as env): engine rows ($A/p11/eng/<row>_k<k>.jsonl) vs vLLM rows ($A/p11/vllm/<row>_k<k>_pm.jsonl), same scorer
(finalize87.score, cap 16384; capped = 0) on both. Per row: acc (mean over seeds), engine - vLLM with item-clustered paired SE (item = mean over the 2 seeds), mean n_gen, A - G gaps per path
and (engine gap - vLLM gap) SE. Also wall / tok/s per path from timing_* (engine) and the vLLM logs."""
import json, sys, glob, os, re, numpy as np
sys.path[:0] = ['/SSD/actquant_rloop/work/rloop/experiments/E-0087/code', '/SSD/actquant_rloop/work/rloop/experiments/E-0074/code', '/SSD/actquant_rloop/work/rloop/experiments/E-0068/code']
import finalize87 as F
from transformers import AutoTokenizer
A = '/SSD/actquant_rloop/E-0126'; tok = AutoTokenizer.from_pretrained('/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16')
ROWS = ['K3A7', 'K3G7', 'K3A12', 'K3G12']; D = {}
def sc(r):
    r.setdefault('model', 'hybrid'); r.setdefault('bench', 'math'); return float(F.score(r, 16384, tok)['correct'])
for path, pat in (('eng', f'{A}/p11/eng/{{r}}_k{{k}}.jsonl'), ('vl', f'{A}/p11/vllm/{{r}}_k{{k}}_pm.jsonl')):
    for r in ROWS:
        for k in (0, 1):
            fn = pat.format(r=r, k=k)
            if not os.path.exists(fn): continue
            rows = [json.loads(l) for l in open(fn)]
            D[(path, r, k)] = {x['id']: dict(v=sc(x), n=x.get('n_tokens', x.get('n_gen')), cap=bool(x['hit_cap']), gen=x['gen_ids']) for x in rows}
def item_mean(path, r):
    ks = [k for k in (0, 1) if (path, r, k) in D]
    if not ks: return None
    ids = sorted(set.intersection(*[set(D[(path, r, k)]) for k in ks]))
    return ids, np.array([np.mean([D[(path, r, k)][i]['v'] for k in ks]) for i in ids]), np.array([np.mean([D[(path, r, k)][i]['n'] for k in ks]) for i in ids]), ks
def se(x): return float(x.std(ddof=1) / np.sqrt(len(x)))
out = {}
print('| row | engine acc | vLLM acc | engine - vLLM (paired SE) | z | n_gen eng / vLLM | seeds eng / vLLM |\n|---|---|---|---|---|---|---|')
M = {}
for r in ROWS:
    e = item_mean('eng', r); v = item_mean('vl', r)
    if e is None or v is None: print(f'| {r} | missing | | | | | |'); continue
    ids = sorted(set(e[0]) & set(v[0])); ie = {i: j for j, i in enumerate(e[0])}; iv = {i: j for j, i in enumerate(v[0])}
    ev = np.array([e[1][ie[i]] for i in ids]); vv = np.array([v[1][iv[i]] for i in ids]); d = ev - vv
    M[r] = (ids, ev, vv)
    print(f'| {r} | {100 * ev.mean():.1f} | {100 * vv.mean():.1f} | {100 * d.mean():+.1f} ± {100 * se(d):.1f} | {d.mean() / max(se(d), 1e-9):+.2f} | {np.mean([e[2][ie[i]] for i in ids]):.0f} / {np.mean([v[2][iv[i]] for i in ids]):.0f} | {e[3]} / {v[3]} |')
print('\nA - G gap per path (paired over items)\n| MB | engine A-G | vLLM A-G | difference (engine gap - vLLM gap) |\n|---|---|---|---|')
for mb in ('7', '12'):
    a, g = f'K3A{mb}', f'K3G{mb}'
    if a not in M or g not in M: continue
    ids = sorted(set(M[a][0]) & set(M[g][0])); f = lambda r, c: np.array([c[M[r][0].index(i)] for i in ids])
    ge = f(a, M[a][1]) - f(g, M[g][1]); gv = f(a, M[a][2]) - f(g, M[g][2]); dd = ge - gv
    print(f'| {mb} | {100 * ge.mean():+.1f} ± {100 * se(ge):.1f} | {100 * gv.mean():+.1f} ± {100 * se(gv):.1f} | {100 * dd.mean():+.1f} ± {100 * se(dd):.1f} |')
print('\ntop-level pass check: |engine - vLLM| <= 2 SE per row, gap difference within its SE')
print('\nspeed\n| run | wall s | tokens | tok/s |\n|---|---|---|---|')
for fn in sorted(glob.glob(f'{A}/p11/eng/timing_*.jsonl')):
    for l in open(fn):
        t = json.loads(l); print(f'| engine {t["arm"]} | {t["wall"]:.0f} | {t["tok"]} | {t["tok_per_s"]:.0f} |')
for fn in sorted(glob.glob(f'{A}/logs/E-0126-p11-v_*.log')):
    txt = open(fn, errors='ignore').read(); d = re.findall(r'done (\S+): 120/120 (\d+)s', txt); g = re.findall(r'\] \d+s gen (\d+) \(\d+ tok/s\)', txt)
    if d and g: print(f'| vLLM {d[-1][0]} | {d[-1][1]} | {g[-1]} | {int(g[-1]) / int(d[-1][1]):.0f} |')
