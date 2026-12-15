"""E-0128 p9 (b, c): rebuild the joint fronts from chunk-measured, window-resolved unit costs and make schedule / static cells for strided129.py.
usage (container, cwd E-0128): python3 code/mksch9.py <costs9.npz> <out_dir> "M list MB" [p8 plan tags for known-answer]
- per window w (0-2K, 2-4K, 4-8K, 8-16K) a DP front over (KV unit, state group) with cost = cost9[w] (NOT clipped)
- schedule S_M<M>: phase p plan = lookup of front p at budget M for length L_p (2K, 4K, 8K, 16K) = argmin cost s.t. total(x, L_p) <= M; one-way demotion x_p = max(x_p, x_{p-1}) (KV and state);
  Lmax = last window with a feasible plan; later phases repeat the last plan (flag 'over')
- static picks ST9_L<L>_M<M>: front of the cumulative cost up to L (window weights = tokens of the window inside [0, L)), same plan in all phases
- KA_<tag>: p8 plan <tag> as a static single-plan schedule (known answer vs the p8 PLAN path)
files: <out>/<tag>.json (T, Wp [4][8][4][2], x per phase, mem MB at L, Lmax), <out>/plan_<tag>.pt (state plan with plan_ph, T), <out>/index.json."""
import json, os, sys
import numpy as np, torch
sys.path.insert(0, 'code'); import enc128 as E, dp128 as D
NOC = sys.argv[1] == '-'; z = None if NOC else np.load(sys.argv[1]); out = sys.argv[2]; Ms = [] if NOC else [float(m) for m in sys.argv[3].split(',')]; kat = sys.argv[4:]
ADJ = bool(os.environ.get('P9ADJ'))      # noise-aware costs: cost = max(delta, SE) per unit-width (no unit is free), made non-decreasing as the width falls
PRE = 'A' if ADJ else ''
if ADJ and z is not None:
    z = dict(kv=np.maximum.accumulate(np.maximum(z['kv'], z['kv_se']), axis=-1), st=np.concatenate([np.zeros_like(z['st'][..., :1]), np.maximum.accumulate(np.maximum(z['st'][..., 1:], z['st_se'][..., 1:]), axis=-1)], -1))
os.makedirs(out, exist_ok=True); E.set_ring('code/reservation.json'); rank = E.load_rank('results/calib128.npz'); Cs = torch.load('calib118.pt', weights_only=False); names = Cs['names']
LS = (2048, 4096, 8192, 16384); T = [2048, 4096, 8192]; EDG = [0, 2048, 4096, 8192, 16384]
fr = [] if NOC else [D.run(z['kv'][w], z['st'][w], rank, None) for w in range(4)]
print('window fronts', [len(f['cost']) for f in fr])
cumw = lambda L: np.array([max(0, min(EDG[w + 1], L) - EDG[w]) for w in range(4)], float) / L
frc = {} if NOC else {L: D.run((cumw(L)[:, None, None] * z['kv']).sum(0), (cumw(L)[:, None, None] * z['st']).sum(0), rank, None) for L in LS}
idx = {}
def tot(f, L): return f['f3'] + E.RING + E.up(L) * f['f2'] + E.QRING + E.STAGE
def pick(f, M, L):
    t = tot(f, L); ok = np.where(t <= M * 1e6)[0]
    return None if len(ok) == 0 else int(ok[np.argmin(f['cost'][ok])])
def write(tag, xs, meta):
    """xs: list of 4 x-vectors (one per phase)."""
    Wp = [E.kv_widths(x) for x in xs]; bits = [E.state_bits(x, rank) for x in xs]
    mem = {str(L): [E.total(xs[p], L) / 1e6 for p in range(4)][min(3, sum(L > t for t in T))] for L in LS}
    json.dump(dict(id=tag, T=T, Wp=Wp, x=[[int(v) for v in x] for x in xs], mem_MB=mem, **meta), open(f'{out}/{tag}.json', 'w'))
    json.dump(dict(W=Wp[0], avg=sum(Wp[0][l][h][k] for l in range(8) for h in range(4) for k in range(2)) / 64, note=tag), open(f'{out}/kv_{tag}.json', 'w'))
    plan = {}; plan_ph = [dict() for _ in range(4)]
    for j, nm in enumerate(names):
        plan[nm] = (torch.tensor(bits[0][j]), Cs['w'][nm])
        for p in range(4): plan_ph[p][nm] = torch.tensor(bits[p][j])
    torch.save({'class': 'GGA', 'bits': 4, 'group': Cs['group'], 'pivots': 0, 'candidates': [2, 4, 6, 8, 16, 32], 'plan': plan, 'plan_ph': plan_ph, 'T': T}, f'{out}/plan_{tag}.pt')
    idx[tag] = dict(meta, mem_MB=mem)
for M in Ms:
    xs = []; Lmax = 0
    for p, L in enumerate(LS):
        i = pick(fr[p], M, L)
        if i is None: break
        x = D.X_of(fr[p], i); x = x if not xs else np.maximum(x, xs[-1]); xs.append(x); Lmax = L
    if not xs: print('M', M, 'infeasible at 2K'); continue
    over = len(xs) < 4
    while len(xs) < 4: xs.append(xs[-1])
    write(f'S_{PRE}M{int(M)}', xs, dict(kind='sched', M=M, Lmax=Lmax, over=over, pred=[float(fr[p]['cost'][pick(fr[p], M, LS[p])]) if pick(fr[p], M, LS[p]) is not None else None for p in range(4)]))
    print('sched M', M, 'Lmax', Lmax, [E.total(xs[min(3, sum(L > t for t in T))], L) / 1e6 for L in LS])
    for L in LS:
        i = pick(frc[L], M, L)
        if i is None: continue
        x = D.X_of(frc[L], i); write(f'ST9{PRE}_L{L // 1024}K_M{int(M)}', [x] * 4, dict(kind='static', M=M, L=L, pred=float(frc[L]['cost'][i])))
for tg in kat:
    p = json.load(open(f'p8/plans/{tg}.json')); x = np.array(p['x'])
    write(f'KA_{tg}', [x] * 4, dict(kind='ka', src=tg))
json.dump(idx, open(f'{out}/index.json', 'w'), indent=1); print(len(idx), 'cells')
