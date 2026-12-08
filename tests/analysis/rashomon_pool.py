# 11-23 REGISTERED (PROJECT.md 'RASHOMON SELECTION'): candidate pool per budget for prior-based selection inside J's statistical tie
# (design (b): the search is benchmark-agnostic; the one-time non-verdict task prior is used only in selection).
# Two pools per budget box (memory at 16K in [b, 1.005 b], the S0 box):
#  T1 ARCHIVE: members of the plain-J stage-2 archive (bo3/<m>_eps_moo4_keep, iter_200) with stored ln J <= min + 2 x 1.96 x SE_max
#  T2 SWEEP:   the two-resource parametric knapsack - every pair (W envelope point, KV envelope point) of the per-module JSD tables
#              (search protocol, 2611161146) whose total memory lies in the box and whose additive J <= min + 2 x 1.96 x SE_max
#              (in log units); the knapsack's own pick is the argmin of this set, the rest are the additive-efficient W / KV splits
#              it discards
# SE_max = the largest per-document SE of a paired ln J difference among the model's finals (S0 vs knapsack, 2611220900_jr4k), the
# 11-14 SR rule's bound. Capped at the 15 lowest per pool per box (the 11-14 rule's measured list size). Writes a ctxfid plan on the
# search protocol (per-document J) for all candidates: ../twin/rash_plan_<m>.json.
import os, sys, json, csv, glob, types, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
from utils.func import get_net_info
m = os.environ.get('M', 'Qwen3-8B'); cfg = json.load(open('config/qwen3.json' if m.startswith('Qwen3') else 'config/llama.json'))[m]
T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'; GS = {'w': 128, 'k': 128, 'v': 128}; nL = cfg['n_block']
mem = lambda a: get_net_info(a, cfg, GS, n_token=16384, residual_length=128, attn_sink=8)['memory'] / 2 ** 30
J4 = {}
for f in glob.glob(f'save/awq_table/2611220900_jr4k/{m}/shard*.jsonl'):
    for x in map(json.loads, open(f)): J4[x['id']] = np.array(x['J'])
ses = []
for k in J4:
    if k.startswith('S0:') and 'knap:' + k[3:] in J4:
        d = np.log(J4[k]) - np.log(J4['knap:' + k[3:]]); ses.append(d.std(ddof=1) / np.sqrt(len(d)))
SE = max(ses); cut = 2 * 1.96 * SE; print(f'{m}: SE_max {SE:.4f} over {len(ses)} finals pairs -> candidate bound ln J <= min + {cut:.3f}')
S0 = list(csv.DictReader(open(f'save/awq_table/2611030000_{m}_{T}_p2sel_moo4_keep/archs.csv')))[:10]
# T1
s = json.load(open(f'save/awq_table/bo3/{m}_eps_moo4_keep/iter_200.stats')); A = [(e[0], float(e[1]), mem(e[0])) for e in s['archive']]
# T2
ns = {}; exec(open('/home1/leesangjun/SJ/actquant/twin/mckp_picks.py').read().split('kk = lambda a')[0].replace("os.chdir('/home1/leesangjun/SJ/actquant/search'); ", ''), ns)
MK = json.load(open(glob.glob(f'save/search/mckp/2611161146_{m}_*/iter_mckp.stats')[0]))['marginals']
REF = {'q': {'w': {k: [4] * nL for k in cfg['linear']}, 'k': [[4, 128]] * nL, 'v': [[4, 128]] * nL}, 'p': {'k': [0] * nL, 'v': [0] * nL}}
TW, TK = ns['table'](MK[0]['modules'], REF), ns['table'](MK[1]['modules'], REF)
dW, dK = np.array([e[1] for e in TW]), np.array([e[1] for e in TK]); m0 = mem(REF)
mW = np.array([mem({**REF, 'q': {**REF['q'], 'w': e[0]['q']['w']}}) - m0 for e in TW])
mK = np.array([mem({'q': {'w': REF['q']['w'], 'k': e[0]['q']['k'], 'v': e[0]['q']['v']}, 'p': e[0]['p']}) - m0 for e in TK])
TOT = m0 + mW[:, None] + mK[None, :]; PRD = dW[:, None] + dK[None, :]
base = min(J4[k].mean() / max(1e-9, 1) for k in J4) * 0 + 1   # additive J has its own offset (reference all-4-bit); compare in log ratio within the box
cf = []; seen = set(); key = lambda a: json.dumps(a, sort_keys=True)
for r in S0:
    b = float(r['budget']); box = [x for x in A if b <= x[2] <= 1.005 * b]; lo = min(x[1] for x in box)
    t1 = sorted([x for x in box if np.log(x[1]) - np.log(lo) <= cut], key=lambda x: x[1])[:15]
    msk = (TOT >= b) & (TOT <= 1.005 * b); ii, jj = np.nonzero(msk); pv = PRD[ii, jj]
    t2 = []
    if len(pv):
        pmin = pv.min(); off = max(0.0, -pmin) + 1e-6                      # additive J measured from the all-4-bit reference: shift to positive
        # one candidate per W / KV split: for each W envelope point the best KV point in the box (the additive optimum at that split),
        # kept if within the bound, then 15 spread evenly over the split (W memory) so the pool spans W-vs-KV allocations, not neighbours
        best = {}
        for q in range(len(pv)):
            i = ii[q]
            if i not in best or pv[q] < pv[best[i]]: best[i] = q
        ok_ = sorted([q for q in best.values() if np.log(pv[q] + off) - np.log(pmin + off) <= cut], key=lambda q: mW[ii[q]])
        keep = [ok_[int(round(x))] for x in np.linspace(0, len(ok_) - 1, min(15, len(ok_)))] if ok_ else []
        keep = list(dict.fromkeys(keep))
        for q in keep:
            i, j = ii[q], jj[q]; t2.append({'q': {'w': TW[i][0]['q']['w'], 'k': TK[j][0]['q']['k'], 'v': TK[j][0]['q']['v']}, 'p': TK[j][0]['p']})
    for src, L_ in (('T1', [x[0] for x in t1]), ('T2', t2)):
        for n, a in enumerate(L_):
            k = key(a)
            if k in seen: continue
            seen.add(k); cf.append(dict(id=f"{src}:{r['budget']}:{n}", arch=a))
    print(f"  {r['budget']}: T1 {len(t1)} (box {len(box)}), T2 {len(t2)} (box pairs {int(msk.sum())})")
q = json.load(open(f'../twin/jr4k_plan_{m}.json')); q['configs'] = cf; q['out'] = f'save/awq_table/2611230600_rash/{m}'
json.dump(q, open(f'../twin/rash_plan_{m}.json', 'w')); print(f'{len(cf)} candidates -> ../twin/rash_plan_{m}.json')
