"""E-0128 p26 Part A analysis. usage (cwd E-0128): python3 code/ana_p26a.py <acc26 dir> <out.md>
Plans: results/p26plans/plans26.json (selected.txt); ref length per item = REF4_pm.jsonl n_gen (KIVI K4 + fp32 state, seed 0). Bins <4096 / 4096-8191 / >=8192 ref tokens.
Per budget: accuracy per plan per bin (item mean over seeds), paired SE vs the best single plan; per-bin best plan vs best single plan (upper bound; split-seed cross-validated version;
permutation null over bin labels); split x bin interaction (permutation of bin labels on interaction SS; slope of (highest-KV minus lowest-KV plan) on log ref length)."""
import json, sys, os
sys.path.insert(0, 'code'); os.environ['E111_LSTAR'] = '0'
import numpy as np, sched121 as S
d = sys.argv[1]; plans = json.load(open('results/p26plans/plans26.json')); sel = open('results/p26plans/selected.txt').read().split()
MODEL = json.load(open('code/reservation.json'))['model']; EX = S.S118.SCR + S.S118.CONV
ref = {}
for l in open(f'{d}/REF4_pm.jsonl'):
    r = json.loads(l); ref[r['id']] = r['n_gen']
BN = ['<4K', '4-8K', '8-16K']; binof = lambda n: 0 if n < 4096 else 1 if n < 8192 else 2
rng = np.random.default_rng(26)
def load(tag):
    by = {}
    for l in open(f'{d}/pu_{tag}.jsonl'):
        r = json.loads(l); by.setdefault(r['id'], {})[r['k']] = (r['value'], r['n_in'], r['n_gen'], r['hit_cap'])
    return by
D = {t: load(t) for t in sel if os.path.exists(f'{d}/pu_{t}.jsonl')}
ids = sorted(ref); ids = [i for i in ids if all(i in D[t] and len(D[t][i]) == 2 for t in D)]
bn = np.array([binof(ref[i]) for i in ids]); N = len(ids)
seeds = sorted({k for t in D for i in ids for k in D[t][i]})
Y = {t: np.array([[D[t][i][k][0] for k in seeds] for i in ids]) * 100 for t in D}      # [item, seed]
se = lambda x: x.std(ddof=1) / len(x) ** .5
def peak(t):
    W = json.load(open(f'results/p26plans/kv_{t}.json'))['W']; fx = plans[t]['state_bytes'] + EX; s = S.Sched(MODEL, 'static', 'X', 1e9, W=W, fixed=fx)
    kv = np.array([s.kvL(128 * k) for k in range(1, 140)], float) + fx + S.QRING; cm = np.maximum.accumulate(kv)
    return float(np.mean([cm[-(-(D[t][i][0][1] + D[t][i][0][2]) // 128) - 1] for i in ids for _ in [0]]) / 1e6 + 0)
out = [f'# p26 Part A: KV:state split x output-length bin ({N} items, seeds {seeds}; bins by REF4 length)', '', 'items per bin: ' + ', '.join(f'{BN[b]} {int((bn == b).sum())}' for b in range(3)), '',
       'State allocation rule for EVERY plan: gradient (E-0118 Eq. 8) head costs x alpha 4.6e-4, state-only multi-choice DP on the bytes left after the KV layout (mkp26.py = mkjoint12 DP). KV layout = uniform base + n_up units upgraded one width (units ranked by p12 builder KV cost drop).', '',
       '| plan | KV widths (K4/K3/K2 units) | mean KV bits | state MB | ledger MB | actual mean peak MB | acc % all | ' + ' | '.join(f'acc {b}' for b in BN) + ' |', '|---|---|---|---|---|---|---|' + '---|' * 3]
budgets = {}
for t in D: budgets.setdefault(plans[t]['T'], []).append(t)
for t in sel:
    if t not in D: continue
    p = plans[t]; m = Y[t].mean(1); kh = p['kv_hist']
    out.append(f"| {t} | {kh['4']}/{kh['3']}/{kh['2']} | {p['kv_bits_mean']:.2f} | {p['state_bytes']/1e6:.2f} | {p['mean_peak']:.2f} | {peak(t):.1f} | {m.mean():.1f} ± {se(m):.1f} | " + ' | '.join(f'{m[bn==b].mean():.1f} ± {se(m[bn==b]):.1f}' for b in range(3)) + ' |')
perm_n = 5000
for T, ts in sorted(budgets.items()):
    ts = sorted(ts, key=lambda t: plans[t]['kv_bits_mean']); M = np.stack([Y[t].mean(1) for t in ts], 1)       # [item, plan]
    out += ['', f'## {T} MB: plans (low -> high KV share) {ts}', '']
    best1 = int(np.argmax(M.mean(0))); out.append(f'best single plan over all items: {ts[best1]} ({M[:, best1].mean():.1f})')
    out += ['', '| bin | n | ' + ' | '.join(ts) + ' | best in bin | best - best-single (pt ± paired SE) |', '|---|---|' + '---|' * len(ts) + '---|---|']
    ub = 0.
    for b in range(3):
        m = M[bn == b]; bb = int(np.argmax(m.mean(0))); dd = m[:, bb] - m[:, best1]; ub += dd.sum()
        out.append(f'| {BN[b]} | {len(m)} | ' + ' | '.join(f'{m[:, j].mean():.1f}' + ('' if j == best1 else f' ({(m[:, j]-m[:, best1]).mean():+.1f}±{se(m[:, j]-m[:, best1]):.1f})') for j in range(len(ts))) + f" | {ts[bb]} | {dd.mean():+.1f} ± {se(dd) if len(dd) > 1 else float('nan'):.1f} |")
    ub /= N
    def gain(M_, bn_):
        b1 = np.argmax(M_.mean(0)); g = 0.
        for b in range(3):
            m = M_[bn_ == b]
            if len(m): g += (m[:, np.argmax(m.mean(0))] - m[:, b1]).sum()
        return g / len(M_)
    null = np.array([gain(M, rng.permutation(bn)) for _ in range(perm_n)])
    out.append(''); out.append(f'upper bound of length-dependent choice (per-bin best - best single, in-sample, selection-biased): {ub:+.2f} pt; permutation null (bin labels shuffled over items) mean {null.mean():+.2f}, 95th pct {np.percentile(null, 95):+.2f}; p = {(null >= ub - 1e-9).mean():.3f}')
    # cross-validated: choose per-bin best plan with seed s, evaluate with the other seed
    cv = []
    for s in range(2):
        A = np.stack([Y[t][:, s] for t in ts], 1); B_ = np.stack([Y[t][:, 1 - s] for t in ts], 1); b1 = np.argmax(A.mean(0)); g = 0.
        for b in range(3):
            sel_b = np.argmax(A[bn == b].mean(0)); g += (B_[bn == b][:, sel_b] - B_[bn == b][:, b1]).sum()
        cv.append(g / N)
    out.append(f'seed-split cross-validated gain (choose on one seed, score on the other; both directions): {cv[0]:+.2f}, {cv[1]:+.2f} pt')
    # interaction SS and permutation
    def iss(M_, bn_):
        gm = M_.mean(0); tot = 0.
        for b in range(3):
            m = M_[bn_ == b]; tot += len(m) * (((m.mean(0) - gm) - (m.mean() - M_.mean())) ** 2).sum()
        return tot
    o_ = iss(M, bn); nn = np.array([iss(M, rng.permutation(bn)) for _ in range(perm_n)])
    out.append(f'split x bin interaction SS = {o_:.1f}; permutation p = {(nn >= o_).mean():.3f}')
    hi, lo = len(ts) - 1, 0; dd = M[:, hi] - M[:, lo]; x = np.log2(np.array([ref[i] for i in ids], float)); x = x - x.mean()
    sl = (x * (dd - dd.mean())).sum() / (x ** 2).sum(); res = dd - dd.mean() - sl * x; sse = (res ** 2).sum() / (N - 2) / (x ** 2).sum() ** .5 if False else np.sqrt((res ** 2).sum() / (N - 2) / (x ** 2).sum())
    out.append(f'contrast {ts[hi]} - {ts[lo]} (high - low KV share) vs log2 ref length: slope {sl:+.2f} ± {sse:.2f} pt per doubling; by bin: ' + ', '.join(f'{BN[b]} {dd[bn==b].mean():+.1f}±{se(dd[bn==b]):.1f}' for b in range(3)))
open(sys.argv[2], 'w').write('\n'.join(out) + '\n'); print('\n'.join(out))
