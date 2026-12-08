# 11-23 (user: 'knapsack is also similar to ours ... why J_r as explicit layer impact?'): the FAIR baseline for any price change -
# the same W / KV knapsack as twin/mckp_picks.py (converged DP-MCKP, 0-clamp, additive memory, lowest predicted loss <= budget),
# but on the SAME price table our search uses: the per-module JSD marginals on the search protocol (save/search/mckp/2611161146_<m>_*),
# either plain (PRICE=J) or re-priced by the J_r rates (PRICE=<rates json>): option damage d -> r_g d per module (W), and for a KV
# option ((b, gs), p): r_kc d((b, gs), 0) + r_kp d((4, 128), p) + 1 x remainder (utils/price_adj.py convention).
# Budgets = the S0 budgets at 16K. Writes save/awq_table/<OUT>/archs.csv. Usage: M=<m> PRICE=J|<rates json> OUT=<dir> python3 ...
import os, sys, json, csv, glob, types, importlib.util, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
from utils.func import get_net_info
from utils.price_adj import PriceAdj, GRP
spec = importlib.util.spec_from_file_location('mp', '/home1/leesangjun/SJ/actquant/twin/mckp_picks.py')
src = open('/home1/leesangjun/SJ/actquant/twin/mckp_picks.py').read().split('kk = lambda a')[0]
ns = {}; exec(src.replace("os.chdir('/home1/leesangjun/SJ/actquant/search'); ", ''), ns); table = ns['table']
m = os.environ.get('M', 'Qwen3-8B'); cfg = json.load(open('config/qwen3.json' if m.startswith('Qwen3') else 'config/llama.json'))[m]
nL = cfg['n_block']; GS = {'w': 128, 'k': 128, 'v': 128}; T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'
st = glob.glob(f'save/search/mckp/2611161146_{m}_*/iter_mckp.stats')[0]; MK = json.load(open(st))['marginals']
PR = os.environ.get('PRICE', 'J')
if PR != 'J':
    P = PriceAdj(PR); r = P.r; th = P.th
    for mo in MK[0]['modules']:
        g = {'self_attn.q_proj': 'qk2', 'self_attn.k_proj': 'qk2', 'self_attn.v_proj': 'vo2', 'self_attn.o_proj': 'vo2'}.get(mo['loc'][0], 'mlp2')
        k = r[f"{g}_{th[mo['loc'][1]]}"]; mo['d'] = [k * x for x in mo['d']]; mo['d_ref'] = k * mo.get('d_ref', 0.0)
    for mo in MK[1]['modules']:
        kind, l = mo['kind'], mo['loc']; c1, c2 = ('kc2', 'kp64') if kind == 'ke' else ('vc2', 'vp64'); t = th[l]; nd = []
        for o, d in zip(mo['options'], mo['d']):
            (bg, p) = o; db = P.dkv(kind, l, bg, 0) if p else d; dp = P.dkv(kind, l, [4, 128], p) if p else 0.0
            nd.append(r[f'{c1}_{t}'] * db + r[f'{c2}_{t}'] * dp + (d - db - dp))
        mo['d'] = nd
REF = {'q': {'w': {k: [4] * nL for k in cfg['linear']}, 'k': [[4, 128]] * nL, 'v': [[4, 128]] * nL}, 'p': {'k': [0] * nL, 'v': [0] * nL}}
TW, TK = table(MK[0]['modules'], REF), table(MK[1]['modules'], REF)
dW, dK = np.array([e[1] for e in TW]), np.array([e[1] for e in TK])
L = int(os.environ.get('L', 16384))   # 11-23: any length (knapsack re-solved at L, memory exact at L)
mem = lambda a: get_net_info(a, cfg, GS, n_token=L, residual_length=128, attn_sink=8)['memory'] / 2 ** 30
m0 = mem(REF); mW = np.array([mem({**REF, 'q': {**REF['q'], 'w': e[0]['q']['w']}}) - m0 for e in TW])
mK = np.array([mem({'q': {'w': REF['q']['w'], 'k': e[0]['q']['k'], 'v': e[0]['q']['v']}, 'p': e[0]['p']}) - m0 for e in TK])
TOT = m0 + mW[:, None] + mK[None, :]; PRD = dW[:, None] + dK[None, :]
S0 = list(csv.DictReader(open(f'save/awq_table/2611030000_{m}_{T}_p2sel_moo4_keep/archs.csv')))[:10]; rows = []
BUD = [{'budget': x['budget']} for x in csv.DictReader(open(os.environ['BUDGETS']))] if os.environ.get('BUDGETS') else S0
for n, r_ in enumerate(BUD):
    b = float(r_['budget']); i, j = np.unravel_index(int(np.argmin(np.where(TOT <= b, PRD + 1e-9 * TOT, np.inf))), PRD.shape)
    a = {'q': {'w': TW[i][0]['q']['w'], 'k': TK[j][0]['q']['k'], 'v': TK[j][0]['q']['v']}, 'p': TK[j][0]['p']}
    rows.append(dict(idx=n, arch_json=json.dumps(a, sort_keys=True), budget=r_['budget'], proxy=round(float(PRD[i, j]), 6), memory_gib=round(float(TOT[i, j]), 4)))
    print(f"  {r_['budget']}: predicted {PRD[i, j]:.5f}, memory {TOT[i, j]:.3f}")
O = f"save/awq_table/{os.environ['OUT']}"; os.makedirs(O, exist_ok=True)
with open(f'{O}/archs.csv', 'w', newline='') as fo:
    wr = csv.DictWriter(fo, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
print(f'{m} PRICE={PR}: W table {len(TW)} x KV table {len(TK)} -> {O}')
