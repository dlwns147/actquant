# 11-23 REGISTERED (PROJECT.md 'PRIOR-PRICED SELECTION'): design (b) - the search stays plain J (benchmark-agnostic); selection
# picks, per budget, the config of the plain-J stage-2 archive with memory at 16K <= b that minimises the prior-priced value
# J_r = J + sum_m (r_g - 1) d_m(b_m) (utils/price_adj.py), r_g = the 8-family NON-verdict rates (tests/analysis/jr_rates_nv_<m>.json,
# precision-weighted, SE-shrunk to 1). Unlike the Rashomon rule there is no tie band: J_r is the posterior-mean price of benchmark
# damage under the map model, and the decision is its argmin over the whole budget set.
# Writes save/awq_table/2611231945_<m>_<T>_jrsel/archs.csv (+ same_as_s0le) and prints J / J_r / parts vs the s0le pick.
import os, sys, json, csv, types, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
from utils.func import get_net_info
from utils.price_adj import PriceAdj
m = os.environ.get('M', 'Qwen3-8B'); cfg = json.load(open('config/qwen3.json' if m.startswith('Qwen3') else 'config/llama.json'))[m]
T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'; P = PriceAdj(f'tests/analysis/jr_rates_nv_{m}.json')
ni = lambda a: get_net_info(a, cfg, {'w': 128, 'k': 128, 'v': 128}, n_token=16384, residual_length=128, attn_sink=8)
# 11-24: RUN=nv8 (prior-guided search, archive values already J_r) or RUN=jctl (plain-J control, values J) and IT=<round> select
# the finals of the PRIOR-GUIDED SEARCH test from those archives by the same rule; RUN unset = the original round-200 plain-J archive
RUN = os.environ.get('RUN', ''); IT = os.environ.get('IT', '200'); JR = RUN == 'nv8'
A = [(e[0], float(e[1])) for e in json.load(open(f'save/awq_table/bo3/{m}_eps_moo4_keep{"_" + RUN if RUN else ""}/iter_{IT}.stats'))['archive']]
A = [(a, v - P(a), ni(a)['memory'] / 2 ** 30, v) if JR else (a, v, ni(a)['memory'] / 2 ** 30, v + P(a)) for a, v in A]
LE = {r['idx']: r for r in csv.DictReader(open(f'save/awq_table/2611231600_{m}_{T}_s0le/archs.csv'))}
key = lambda a: json.dumps(a, sort_keys=True); rows = []
for i, r in LE.items():
    b = float(r['budget']); c = [x for x in A if x[2] <= b]; g = min(c, key=lambda x: x[3]); s = json.loads(r['arch_json'])
    same = key(g[0]) == key(s); ps = [x for x in A if key(x[0]) == key(s)][0]
    rows.append(dict(idx=i, arch_json=key(g[0]), budget=r['budget'], j=g[1], jr=round(g[3], 6), memory_gib=round(g[2], 4), same_as_s0le=same))
    f = lambda a: {k: round(float(ni(a)[k]), 2) for k in ('wbits', 'kbits', 'vbits', 'kvdim')}
    print(f"  {r['budget']}: pick J {g[1]:.4f} J_r {g[3]:.4f} {f(g[0])} | s0le J {ps[1]:.4f} J_r {ps[3]:.4f}{' = s0le' if same else ''}")
O = f'save/awq_table/2611231945_{m}_{T}_jrsel' if not RUN else f'save/awq_table/2611241010_{m}_{T}_{RUN}{IT}sel'; os.makedirs(O, exist_ok=True)
with open(O + '/archs.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f'{m}: -> {O}, {sum(not x["same_as_s0le"] for x in rows)} picks differ from s0le')
