"""E-0099 exec_3: re-run the gold / empty / half scorer tests for RULER (4 tasks) and every HELMET cell, in ONE process that has the HELMET repo's `data` module loaded first
(the condition that gave the exec_2 ImportError). Writes results/probes/gold_tests3.json. CPU job, cwd = E-0099."""
import json, os, re, sys
sys.path[:0] = ['/SSD/actquant_rloop/E-0099/data/helmet_data/pylib', '/SSD/actquant_rloop/E-0099/data/helmet_data/repo']
import data as HELMET_DATA   # shadowing module, loaded on purpose
import utils as HU
import tasks99 as T
src = open('code/post299.py').read(); src = src[src.index('def helmet('):src.index('cache = {}')]
ns = dict(HU=HU); exec(src, ns); helmet = ns['helmet']
ITEMS = '/SSD/actquant_rloop/E-0099/items'; out = {}
def gold_text(t, x):
    g = x['gold']
    if t == 'ru_qa2': return ' ' + g[0]
    return ' ' + ' '.join(g)
for t in T.RULER_TASKS:
    its = T.load(t, '/SSD/huggingface/Qwen/Qwen3-8B', n_ruler=20)[:20]; res = {'gold': [], 'empty': [], 'half': []}
    for x in its:
        g = gold_text(t, x)
        for k, s in (('gold', g), ('empty', ''), ('half', g[:len(g) // 2])): res[k].append(T.score(t, x, s)['value'])
    out[t] = dict(n=len(its), **{k: sum(v) / len(v) for k, v in res.items()}, gold_below_1=[x['id'] for x, v in zip(its, res['gold']) if v < 1][:5]); print(t, out[t], flush=True)
for m in ('dense', 'hybrid'):
    for f in sorted(os.listdir(f'{ITEMS}/{m}')):
        if not f.startswith('he_'): continue
        t = f[:-5]; its = json.load(open(f'{ITEMS}/{m}/{f}'))[:20]; res = {'gold': [], 'empty': [], 'half': []}
        for x in its:
            a = x['gold']; a = a if isinstance(a, str) else a[0]
            while isinstance(a, list): a = a[0]
            if t == 'he_infbench_mc': a = x['gold'][1]
            for k in res:
                txt = '' if k == 'empty' else a if k == 'gold' else a[:len(a) // 2]
                if t == 'he_msmarco' and k != 'empty': txt = ' ' + txt
                try: res[k].append(helmet(t, x, txt))
                except Exception as e: res[k].append(None); out.setdefault('errors', []).append(f'{m}|{t}|{k}|{e!r}'[:200])
        v = lambda k: [y for y in res[k] if y is not None]
        out[f'{m}|{t}'] = dict(n=len(its), **{k: (sum(v(k)) / len(v(k)) if v(k) else None) for k in res}); print(m, t, out[f'{m}|{t}'], flush=True)
json.dump(out, open('results/probes/gold_tests3.json', 'w'), indent=1)
