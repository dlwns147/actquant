# 11-24 (goal: efficient search; criticism: our stage 2 spends 10,000 J evaluations, the knapsack's table ~2,000): how many stage-2
# evaluations do the FINALS need? Replays the plain-J stage-2 archive (bo3/<m>_eps_moo4_keep, append-only: round k = the first
# n_archive[k] entries of iter_200.stats, iter_history.json) and, per round, picks per budget the lowest-J config with memory at 16K <= b
# (the s0le rule). Prints per round: evaluations so far, picks that differ from round 200, and the worst / median ratio
# J(pick at round k) / J(pick at round 200). Usage: M=<m> python3 tests/analysis/pick_convergence.py
import os, sys, json, csv, types, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
from utils.func import get_net_info
m = os.environ.get('M', 'Qwen3-8B'); cfg = json.load(open('config/qwen3.json' if m.startswith('Qwen3') else 'config/llama.json'))[m]
T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'
ni = lambda a: get_net_info(a, cfg, {'w': 128, 'k': 128, 'v': 128}, n_token=16384, residual_length=128, attn_sink=8)['memory'] / 2 ** 30
B = [float(r['budget']) for r in csv.DictReader(open(f'save/awq_table/2611231600_{m}_{T}_s0le/archs.csv'))]
D = f'save/awq_table/bo3/{m}_eps_moo4_keep'; H = json.load(open(D + '/iter_history.json'))
A = json.load(open(D + '/iter_200.stats'))['archive']
J = np.array([float(e[1]) for e in A]); M_ = np.array([ni(e[0]) for e in A])
def picks(n):
    out = []
    for b in B:
        ok = np.flatnonzero(M_[:n] <= b); out.append(int(ok[np.argmin(J[ok])]) if len(ok) else -1)
    return out
pf = picks(len(A)); Jf = J[pf]
print(f'{m}: {len(A)} configs in the round-200 archive; budgets {B}')
for r in [0] + [k for k in (1, 2, 5, 10, 20, 30, 40, 60, 80, 100, 120, 150, 200) if str(k) in H]:
    n = H[str(r)]['n_archive'] if r else min(int(H[k]['n_archive']) for k in H) - 50   # round 0 = the seed set (round 1 adds one batch of 50)
    p = picks(n); ok = [i for i, x in enumerate(p) if x >= 0]
    ratio = np.array([J[p[i]] / Jf[i] for i in ok])
    print(f'  round {r:3d}: {n:6d} evaluations | picks differing from round 200: {sum(p[i] != pf[i] for i in range(len(B)))}/10 | '
          f'J(pick)/J(final) median {np.median(ratio):.3f}, worst {ratio.max():.3f} (at {B[ok[int(np.argmax(ratio))]]})')
