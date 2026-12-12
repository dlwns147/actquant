"""E-0109 table (tf5 env, cd $TF5): python analyze109.py > table.md. Arms K (E-0098 x17 prod / E-0108 zebra_prod), K3S5 (same), K3G5, K3G6.
MATH e90: correctness via finalize87.score(row, 16384, tok) (as score98v). Zebra: zebra_score cell_acc on text after </think> (as score108z).
Bins by the A0 row's output length (MATH <4K, 4-8K, 8-16K, cap; Zebra <10K, 10-13K, 13-16K, cap). MB/seq = bytes_formula(plan, pw_m=8) at fixed per-sequence size (the
state is length independent; KV3 g128 bytes at the item's length added: see report). Paired bootstrap 10,000 resamples, seed 0."""
import json, os, sys, numpy as np
sys.path[:0] = ['/SSD/actquant_rloop/work/rloop/experiments/E-0087/code', '/SSD/actquant_rloop/work/rloop/experiments/E-0074/code', '/SSD/actquant_rloop/work/rloop/experiments/E-0068/code', '/SSD/actquant_rloop/work/rloop/experiments/E-0099/code']
import finalize87 as F
from tasks99 import zebra_score
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B')
S = '/SSD/actquant_rloop'; X = S + '/E-0109'; CAP = 16384
ZI = {x['id']: x for x in json.load(open(S + '/work/rloop/experiments/E-0106/results/raw/items/zebra.json'))}
def rd(fn): return [json.loads(l) for l in open(fn)] if os.path.exists(fn) else []
def math(fn):
    d = {}
    for r in rd(fn):
        s = F.score(r, CAP, tok); d[r['id']] = dict(c=float(s['correct']), cap=float(len(r['gen_ids']) >= CAP and not s.get('stopped', False)), n=min(len(r['gen_ids']), CAP))
    return d
def zeb(fn):
    d = {}
    for r in rd(fn):
        s = zebra_score(r['text'].split('</think>')[-1], ZI[r['id']]['gold']); d[r['id']] = dict(c=s['cell_acc'], cap=float(r['hit_cap']), n=r['n_gen'])
    return d
SRC = {'math': {'A0': S + '/E-0098/x17/prod/A0_e90.jsonl', 'K': S + '/E-0098/x17/prod/K_e90.jsonl', 'K3S5': S + '/E-0098/x17/prod/K3S5_e90.jsonl',
                'K3G5': X + '/math/K3G5_e90.jsonl', 'K3G6': X + '/math/K3G6_e90.jsonl'}, 'zebra': {'A0': S + '/E-0108/zebra_prod/zebra/A0.jsonl', 'K': S + '/E-0108/zebra_prod/zebra/K.jsonl',
        'K3S5': S + '/E-0108/zebra_prod/zebra/K3S5.jsonl', 'K3G5': X + '/zebra_G5/zebra/K3S5.jsonl', 'K3G6': X + '/zebra_G6/zebra/K3S5.jsonl'}}
BINS = {'math': [(0, 4096, '<4K'), (4096, 8192, '4-8K'), (8192, 16384, '8-16K'), (16384, 10**9, 'cap')], 'zebra': [(0, 10000, '<10K'), (10000, 13000, '10-13K'), (13000, 16384, '13-16K'), (16384, 10**9, 'cap')]}
MB = json.load(open(X + '/results/bytes.json')); k = {n: [v for kk, v in MB.items() if kk.endswith(f)][0]['state_pw8']['bytes'] / 2**20 for n, f in [('K3S5', 'gga_plan.pt'), ('K3G5', 'b5.pt'), ('K3G6', 'b6.pt')]}
rng = np.random.default_rng(0)
def boot(a, b):
    ids = sorted(set(a) & set(b)); d = np.array([a[i]['c'] - b[i]['c'] for i in ids])
    if not len(d): return 'n/a'
    m = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)]; return f'{d.mean():+.3f} [{np.percentile(m, 2.5):+.3f}, {np.percentile(m, 97.5):+.3f}] n={len(d)}'
for bench in ('math', 'zebra'):
    D = {a: (math if bench == 'math' else zeb)(fn) for a, fn in SRC[bench].items()}
    print(f'\n### {bench}\n| arm | n | acc pooled | cap rate | mean tokens | state MB/seq (+PW8) | ' + ' | '.join(b[2] for b in BINS[bench]) + ' |\n|---|---|---|---|---|---|' + '---|' * 4)
    a0 = D['A0']
    for a, d in D.items():
        if not d: continue
        cells = []
        for lo, hi, nm in BINS[bench]:
            ids = [i for i in d if i in a0 and lo <= a0[i]['n'] < hi] if nm != 'cap' else [i for i in d if i in a0 and a0[i]['cap']]
            cells.append(f'{np.mean([d[i]["c"] for i in ids]):.3f} (n={len(ids)})' if ids else '-')
        print(f'| {a} | {len(d)} | {np.mean([v["c"] for v in d.values()]):.3f} | {np.mean([v["cap"] for v in d.values()]):.3f} | {np.mean([v["n"] for v in d.values()]):.0f} | {k.get(a, 0):.2f} | ' + ' | '.join(cells) + ' |')
    for a in ('K3G5', 'K3G6'):
        if D[a]: print(f'\n- {a} - K3S5: {boot(D[a], D["K3S5"])}; {a} - K: {boot(D[a], D["K"])}')
