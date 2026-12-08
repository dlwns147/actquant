# 11-23 REGISTERED (PROJECT.md 'RASHOMON SELECTION'): steps 2-3. Per budget: band = candidates whose paired 16-document bootstrap
# 95 % CI of ln J vs the box's lowest-J measured candidate reaches 0; pick = the band member with the lowest prior-priced J_r
# (non-verdict rates). Arms R1 (T1 pool only) and R2 (T1 u T2). Also writes the GRID baseline (lowest measured J per box among the
# split-grid seed configs). Output dirs save/awq_table/2611230600_<m>_<T>_{rashR1,rashR2,grid}/archs.csv (+ same_as_s0 flags).
import os, sys, json, csv, glob, types, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
from utils.func import get_net_info
from utils.price_adj import PriceAdj
m = os.environ.get('M', 'Qwen3-8B'); cfg = json.load(open('config/qwen3.json' if m.startswith('Qwen3') else 'config/llama.json'))[m]
T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'
RATES = os.environ.get('RATES') or (f'tests/analysis/jr_rates_nv_{m}.json' if os.path.exists(f'tests/analysis/jr_rates_nv_{m}.json') else f'tests/analysis/jr_rates_nv6_{m}.json')
P = PriceAdj(RATES); print(f'{m}: prior {RATES}')
mem = lambda a: get_net_info(a, cfg, {'w': 128, 'k': 128, 'v': 128}, n_token=16384, residual_length=128, attn_sink=8)['memory'] / 2 ** 30
plan = json.load(open(f'../twin/rash_plan_{m}.json')); C = {c['id']: c['arch'] for c in plan['configs']}
R = {}
for f in glob.glob(f'save/awq_table/2611230600_rash/{m}/shard*.jsonl'):
    for x in map(json.loads, open(f)): R[x['id']] = np.array(x['J'])
print(f'{len(R)} / {len(C)} candidates measured')
S0 = list(csv.DictReader(open(f'save/awq_table/2611030000_{m}_{T}_p2sel_moo4_keep/archs.csv')))[:10]
rg = np.random.default_rng(0); key = lambda a: json.dumps(a, sort_keys=True); out = {'rashR1': [], 'rashR2': [], 'grid': []}
G = json.load(open(glob.glob(f'save/awq_table/rescored/{m}_seed_grid512_gjsdlogkeep_reg/iter_0.stats')[0]))['archive']
G = [(e[0], float(e[1]), mem(e[0])) for e in G]
for i, r in enumerate(S0):
    b = r['budget']; ids = [k for k in R if k.split(':')[1] == b]
    s0k = key(json.loads(r['arch_json']))
    for arm, pools in (('rashR1', ('T1',)), ('rashR2', ('T1', 'T2'))):
        cand = [k for k in ids if k.split(':')[0] in pools]
        if not cand: continue
        best = min(cand, key=lambda k: R[k].mean()); band = []
        for k in cand:
            d = np.log(R[k]) - np.log(R[best]); bs = [d[rg.integers(len(d), size=len(d))].mean() for _ in range(2000)]
            if np.percentile(bs, 2.5) <= 0: band.append(k)
        pick = min(band, key=lambda k: R[k].mean() + P(C[k]))
        out[arm].append(dict(idx=i, arch_json=json.dumps(C[pick]), budget=b, kind=arm, pick=pick, band=len(band), j=round(float(R[pick].mean()), 6),
                             jr=round(float(R[pick].mean() + P(C[pick])), 6), same_as_s0=key(C[pick]) == s0k))
        print(f"  {b} {arm}: {len(cand)} candidates, band {len(band)}, pick {pick} (J {R[pick].mean():.5f}, J_r {R[pick].mean() + P(C[pick]):.5f}){' = S0' if key(C[pick]) == s0k else ''}")
    bf = float(b); box = [x for x in G if bf <= x[2] <= 1.005 * bf]
    if box:
        g = min(box, key=lambda x: x[1]); out['grid'].append(dict(idx=i, arch_json=json.dumps(g[0]), budget=b, kind='grid', pick='grid', band=len(box), j=g[1], jr='', same_as_s0=key(g[0]) == s0k))
    else: print(f'  {b} grid: no split-grid config in the box')
for arm, rows in out.items():
    if not rows: continue
    O = f'save/awq_table/2611230600_{m}_{T}_{arm}'; os.makedirs(O, exist_ok=True)
    with open(f'{O}/archs.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f'-> {O} ({len(rows)} rows, {sum(not x["same_as_s0"] for x in rows)} differ from S0)')
