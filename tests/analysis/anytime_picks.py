# 11-30 NOISE-FLOOR STOPPING ANALYSIS (registered PROJECT.md 11-30 19:1x): anytime incumbents of the plain-J stage-2 search per verdict budget
import sys, json, csv, numpy as np
sys.path.insert(0, '.')
from utils.func import get_net_info
T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'
for m in ('Qwen3-8B', 'Llama-3.1-8B-Instruct'):
    cfg = json.load(open('config/qwen3.json' if m.startswith('Qwen3') else 'config/llama.json'))[m]
    mem = lambda a: get_net_info(a, cfg, {'w': 128, 'k': 128, 'v': 128}, n_token=16384, residual_length=128, attn_sink=8)['memory'] / 2 ** 30
    A = json.load(open(f'save/awq_table/bo3/{m}_eps_moo4_keep/iter_200.stats'))['archive']; S = list(csv.DictReader(open(f'save/awq_table/2611231600_{m}_{T}_s0le/archs.csv')))
    J = np.array([x[1] for x in A]); M = np.array([mem(x[0]) for x in A]); B = [float(r['budget']) for r in S]
    ends = [520 + 50 * r for r in range(0, 201)]; G = np.full((len(B), len(ends)), np.nan); pick_round = []
    for i, b in enumerate(B):
        ok = M <= b; best = np.inf; bi = -1; first = None
        for r, e in enumerate(ends):
            sel = np.where(ok[:e])[0]
            if len(sel): j = sel[np.argmin(J[sel])]; G[i, r] = np.log(J[j]); bi = j
        fin = bi; pick_round.append(next(r for r, e in enumerate(ends) if fin < e))
        same = json.dumps(A[fin][0], sort_keys=True) == json.dumps(json.loads(S[i]['arch_json']), sort_keys=True)
        print(f'  {m[:5]} budget {b}: final pick archive #{fin} found in round {pick_round[-1]}; equals s0le arch: {same}; ln J gap at round 25 / 50 / 100: {G[i, 25] - G[i, -1]:+.3f} / {G[i, 50] - G[i, -1]:+.3f} / {G[i, 100] - G[i, -1]:+.3f}')
    gap = G - G[:, -1:]
    for fl in (0.02, 0.05):
        rs = next(r for r in range(len(ends)) if (gap[:, r:] <= fl).all())
        print(f'== {m}: first round after which every budget stays within {fl} ln J of its final pick: r* = {rs} ({ends[rs]} evaluations, {100 * ends[rs] / ends[-1]:.0f} % of the cost)')
    imp = np.diff(G, axis=1)   # <= 0
    for W in (10, 20, 40):
        stop = next((r for r in range(W, len(ends)) if (G[:, r - W] - G[:, r] < 0.02).all()), None)
        print(f'   rule "all budgets improved < 0.02 ln J over the last {W} rounds": stops at round {stop}; gap to final there: max {np.nanmax(gap[:, stop]) if stop is not None else float("nan"):.3f}, budgets beyond 0.02: {int((gap[:, stop] > 0.02).sum()) if stop is not None else -1}')
