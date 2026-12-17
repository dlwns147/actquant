"""E-0128 p70: joint KV x state DP in ONE currency: every unit's cost = mean over 64 windows of JSD(unquantized reference, cell with ONLY that unit quantized), same path
(W4 weights, fp32 compute, fp32 state, unquantized KV, last 512 tokens, stride 128). State: 768 heads x {2,3,4,6,8} from p69 (costs69.npz, clip>=0 + isotonic as mkp69dp 'H');
KV: 16 units (8 attention layers x K/V) x {4,3,2} from p70 (costs70.npz, clip>=0 + isotonic 4<=3<=2). No alpha. One exact multiple-choice knapsack on the p62 ledger (mkjoint12), budget lowered until exact mean peak <= target.
usage (cwd E-0128, login node, OMP_NUM_THREADS=8): python3 code/mkp70.py <costs69.npz> <costs70.npz> <outdir> [targets=72,82.18,93.10]"""
import sys, os, json
cz, ck, out = sys.argv[1:4]; TG = [float(x) for x in (sys.argv[4] if len(sys.argv) > 4 else '72,82.18,93.10').split(',')]; os.makedirs(out, exist_ok=True)
sys.argv = ['mkjoint12', 'results/p52/_calib6.npz', out + '/_scratch']
import mkjoint12 as M, numpy as np
n = M.n; hb = M.hb; KW = M.KW; KU = M.KU
Z = np.load(cz); assert Z['meas'].all(), 'p69 grid incomplete'
c = np.maximum(Z['mean'], 0)
for k in range(1, 5): c[:, k] = np.minimum(c[:, k], c[:, k - 1])                       # widths 2,3,4,6,8: cost non-increasing in width
K = np.load(ck); assert K['meas'].all(), 'p70 grid incomplete'
kvc = np.maximum(K['mean'], 0)                                                          # [16,3] widths 4,3,2
for i in range(1, 3): kvc[:, i] = np.maximum(kvc[:, i], kvc[:, i - 1])
assert KW == [4, 3, 2]
SW5 = [2, 3, 4, 6, 8]; SU = np.array([hb(w) // 128 for w in SW5]); res = {}
cm0 = np.full((n + 16, 5), np.inf); un0 = np.zeros((n + 16, 5), dtype=np.int64)
cm0[:n] = c; un0[:n] = SU[None]; cm0[n:, :3] = kvc; un0[n:, :3] = KU[None]
def solve(T):
    tot = T * 1e6 - M.C0 - M.QPH * n - 4 * 24
    for dec in range(0, 800):
        ch, tt = M.dp(cm0, un0, int(tot // 128) - dec)
        bits = np.array([SW5[x] for x in ch[:n]]); Wk = np.array([KW[x] for x in ch[n:]])
        mp, W = M.peak_of(Wk, bits)
        if mp <= T * 1e6: return bits, Wk, mp, W, dec
    raise SystemExit('no feasible')
for T in TG:
    bits, Wk, mp, W, dec = solve(T); tg = f'P70J{int(round(T)) if T != 82.18 else 82}'
    sb = int(sum(hb(int(x)) for x in bits) + M.QPH * n + 4 * 24)
    np.save(f'{out}/bits_{tg}.npy', bits); json.dump(dict(W=W), open(f'{out}/kv_{tg}.json', 'w'))
    pk = float(sum(kvc[u, KW.index(int(Wk[u]))] for u in range(16))); ps = float(sum(c[h, SW5.index(int(bits[h]))] for h in range(n)))
    r = dict(target=T, mean_peak_MB=mp / 1e6, rel_target=mp / (T * 1e6) - 1, state_bytes=sb, state_MB=sb / 1e6, kv_widths=[int(x) for x in Wk], kv_hist={int(w): int((Wk == w).sum()) for w in KW},
             state_hist={int(w): int((bits == w).sum()) for w in SW5}, pred_total_e6=(pk + ps) * 1e6, pred_kv_e6=pk * 1e6, pred_state_e6=ps * 1e6, dec=dec)
    short = {'P70J72': 'C72', 'P70J82': 'C82', 'P70J93': 'C93'}[tg]
    if os.path.exists(f'results/p62/bits_{short}.npy'):
        bq = np.load(f'results/p62/bits_{short}.npy'); wq = json.load(open(f'results/p62/kv_{short}.json'))['W']; wq = [wq[l][0][k] for l in range(8) for k in range(2)]
        r['vs_p62_' + short] = dict(state_heads_differ=int((bq != bits).sum()), kv_units_differ=int(sum(int(a) != int(b) for a, b in zip(wq, Wk))), p62_kv_widths=[int(x) for x in wq],
                                     pred_total_e6_of_p62_plan_in_p70_currency=float((sum(kvc[u, KW.index(int(wq[u]))] for u in range(16)) + sum(c[h, SW5.index(int(bq[h]))] for h in range(n))) * 1e6))
    res[tg] = r; print(tg, json.dumps(r))
json.dump(res, open(out + '/check70.json', 'w'), indent=1)
