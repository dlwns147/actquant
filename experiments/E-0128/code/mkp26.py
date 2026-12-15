"""E-0128 p26 Part A: joint plans that differ ONLY in the KV:state split. KV layout = uniform base width + n_up units upgraded one width (units ranked by the p12 builder's KV cost drop,
kvc[u,w_base]-kvc[u,w_up]); state = ONE rule: gradient Eq.8 DP (calib128.npz x alpha 4.6e-4, state-only multi-choice knapsack on the remaining budget, mkjoint12.dp).
usage (cwd E-0128): python3 code/mkp26.py <outdir>"""
import sys, os, json
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
sys.argv = ['mkjoint12', 'results/calib118_cost.npz', out + '/_scratch']
import mkjoint12 as M, numpy as np
S = M.S; n = M.n
def build(T, Wk, tag):
    kvb = float(sum(M.slope * (32 * w + 8) for w in Wk)) / 1.0     # placeholder, replaced by ledger below
    # budget for state: bisect on DP budget so that the exact ledger mean peak lands within [T-0.15, T] MB
    tot = T * 1e6 - M.C0 - M.QPH * n - 4 * 24
    W = [[[int(Wk[2 * l + k]) for k in (0, 1)] for _ in range(S.NKV)] for l in range(S.NL)]
    kvmean = M.meanpeak(W, 0) - M.meanpeak(S.uniform(2), 0) + M.C0 + M.slope * S.plan_tok(S.uniform(2)) - M.C0   # not used
    mp0, _ = M.peak_of(Wk, np.full(n, 2))
    # peak = mp0 - state(2bit everywhere) + state(bits): DP over extra units
    base_sb = int(sum(M.hb(2) for _ in range(n)) + M.QPH * n + 96)
    lo, hi = 0, int(1e9 // 128)
    best = None
    budget_units = int((T * 1e6 - (mp0 - base_sb)) // 128)       # state bytes available in 128-B units
    for dec in range(0, 400):
        bu = budget_units - dec * 8
        try: ch, tt = M.dp(M.stc, np.tile(M.SU, (n, 1)), bu - (M.QPH * n + 96) // 128)
        except Exception as e: return None
        bits = np.array([M.SW[j] for j in ch]); mp, W = M.peak_of(Wk, bits)
        if mp <= T * 1e6 + 1e5: best = (bits, mp, W, tt); break
    return best
if __name__ == '__main__':
    kvc = M.kvc; KW = M.KW
    def layout(base, up):
        """base width b, upgrade the `up` units with the largest KV cost drop to b+1"""
        Wk = np.full(16, base)
        if up:
            j0 = KW.index(base); j1 = KW.index(base + 1)
            order = np.argsort(-(kvc[:, j0] - kvc[:, j1]))[:up]; Wk[order] = base + 1
        return Wk
    plans = {72: [(2, 0), (2, 4), (2, 8), (2, 10), (2, 12)], 82: [(2, 0), (2, 8), (3, 0), (3, 2), (3, 3), (3, 4), (2, 12), (2, 16)], 93: [(2, 0), (2, 8), (3, 0), (3, 4), (3, 8), (3, 10), (3, 12)]}
    res = {}
    for T, lst in plans.items():
        for base, up in lst:
            Wk = layout(base, up); tag = f'P{T}_K{base}u{up}'
            b = build(T if T != 82 else 82.18, Wk, tag) if T != 93 else build(93.10, Wk, tag)
            if b is None: print(tag, 'infeasible'); continue
            bits, mp, W, tt = b
            sb = int(sum(M.hb(int(x)) for x in bits) + M.QPH * n + 96)
            np.save(f'{out}/bits_{tag}.npy', bits); json.dump(dict(W=W), open(f'{out}/kv_{tag}.json', 'w'))
            res[tag] = dict(T=T, kv_hist={int(w): int((Wk == w).sum()) for w in KW}, Wk=[int(x) for x in Wk], state_bytes=sb, mean_peak=mp / 1e6,
                            state_hist={int(w): int((bits == w).sum()) for w in M.SW}, kv_bits_mean=float(np.mean(Wk)), pred_state_jsd=float(sum(M.stc[i, M.SW.index(int(x))] for i, x in enumerate(bits))), pred_kv_jsd=float(sum(kvc[u, KW.index(int(Wk[u]))] for u in range(16))))
            print(tag, json.dumps(res[tag]))
    json.dump(res, open(f'{out}/plans26.json', 'w'), indent=1)
