# REGISTERED 11-22 (PROJECT.md 'I2 REGISTERED'): FILTER step of filter-then-rank. Per budget box the 15 lowest-J_r configs of the final J_r
# archive, re-measured per document on the search protocol (save/awq_table/2611221720_i2band/<m>, tests/far_read.py ctxfid);
# J_r per document = J_d + adj(x) (adj is document-free); band = configs whose paired 16-document bootstrap 95 % CI of
# ln J_r(c) - ln J_r(best) reaches 0. Writes the RANK plan ../twin/i2rank_plan_<m>.json (ansfid, RULER-style seed-7 prompts).
import os, sys, json, glob, numpy as np
sys.path.insert(0, '.')
from utils.price_adj import PriceAdj
m = os.environ.get('M', 'Qwen3-8B'); P = PriceAdj(f'tests/analysis/jr_rates_{m}.json'); rg = np.random.default_rng(0)
plan = json.load(open(f'../twin/i2band_plan_{m}.json')); C = {c['id']: c for c in plan['configs']}
R = {}
for f in glob.glob(f'save/awq_table/2611221720_i2band/{m}/shard*.jsonl'):
    for x in map(json.loads, open(f)): R[x['id']] = np.array(x['J'])
print(f'{len(R)} / {len(C)} configs measured')
bands = {}
for b in sorted({k.split(':')[1] for k in C}, key=float):
    ids = [k for k in C if k.split(':')[1] == b and k in R]
    if not ids: continue
    Jr = {k: R[k] + P(C[k]['arch']) for k in ids}; best = min(ids, key=lambda k: Jr[k].mean())
    band = []
    for k in ids:
        d = np.log(Jr[k]) - np.log(Jr[best]); bs = [d[rg.integers(len(d), size=len(d))].mean() for _ in range(2000)]
        if np.percentile(bs, 2.5) <= 0: band.append(k)
    bands[b] = dict(best=best, band=band)
    print(f'  {b}: {len(ids)} measured, band {len(band)} (best {best}, mean J_r {Jr[best].mean():.5f})')
json.dump(bands, open(f'tests/analysis/i2_bands_{m}.json', 'w'))
ref = json.load(open(f'../twin/ctxfid_plan_{m}.json'))['reference']
cf = [dict(id=k, arch=C[k]['arch']) for b in bands.values() for k in b['band']]
rp = dict(ansfid=True, protocol=plan['protocol'], reference=ref, configs=cf, longbench={}, max_length=16384, gen_cap=32,
          ruler=dict(seed=7, n=4, length=16384, gen=32), out=f'save/awq_table/2611221720_i2rank/{m}')
json.dump(rp, open(f'../twin/i2rank_plan_{m}.json', 'w')); print(f'rank plan: {len(cf)} band configs -> ../twin/i2rank_plan_{m}.json')
