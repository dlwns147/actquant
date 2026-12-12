"""E-0098 exec_22 (D-081 c): MATH short200 items 0-99, cap 8,192: packed engine rows (engine98u x19/m8k, engine98x x22/m8k*) vs the vLLM
fake-quant rows of the same arm (x17/prod/<arm>_short200.jsonl, ran to 16,384; scored at cap 8,192 = tokens past 8,192 do not count),
paired by item (finalize87.score / paired, 95 % bootstrap). usage (tf5 env, cd $TF5): python score22.py <out.json> <label>=<dir> [...]"""
import json, os, sys
sys.path[:0] = ['/SSD/actquant_rloop/work/rloop/experiments/E-0087/code', '/SSD/actquant_rloop/work/rloop/experiments/E-0074/code', '/SSD/actquant_rloop/work/rloop/experiments/E-0068/code']
import finalize87 as F
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B')
CAP = 8192; V = '/SSD/actquant_rloop/E-0098/x17/prod'
out = sys.argv[1]; dirs = dict(a.split('=', 1) for a in sys.argv[2:])


def load(fn, ids=None):
    d = {}
    if not os.path.exists(fn): return d
    for l in open(fn):
        r = json.loads(l)
        if ids is not None and r['id'] not in ids: continue
        s = F.score(r, CAP, tok); d[r['id']] = dict(c=float(s['correct']), n=min(len(r['gen_ids']), CAP))
    return d


res = {}; L = ['| engine | arm | n | acc packed | acc vLLM fake (same items, cap 8K) | diff packed - vLLM [95% boot] | mean tokens packed / vLLM |', '|---|---|---|---|---|---|---|']
for lab, D in dirs.items():
    for a in ('R', 'K', 'K2', 'S5', 'K3S5', 'K2S5'):
        p = load(f'{D}/{a}.jsonl')
        if not p: continue
        v = load(f'{V}/{a}_short200.jsonl', set(p))
        pr = F.paired({k: x['c'] for k, x in p.items()}, {k: x['c'] for k, x in v.items()})
        m = lambda d, f: sum(f(x) for x in d.values()) / max(len(d), 1)
        res[f'{lab}_{a}'] = dict(engine=lab, arm=a, n=len(p), n_v=len(v), acc_p=m(p, lambda x: x['c']), acc_v=m(v, lambda x: x['c']), paired=pr,
                                 tok_p=m(p, lambda x: x['n']), tok_v=m(v, lambda x: x['n']))
        r = res[f'{lab}_{a}']
        L.append(f"| {lab} | {a} | {len(p)} | {r['acc_p']:.3f} | {r['acc_v']:.3f} ({len(v)}) | {pr['diff']:+.3f} [{pr['lo']:+.3f}, {pr['hi']:+.3f}] | {r['tok_p']:.0f} / {r['tok_v']:.0f} |")
json.dump(res, open(out, 'w'), indent=1); print('\n'.join(L))
