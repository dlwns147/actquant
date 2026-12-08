# 12-01 read of the MLP TANGENT SCREEN (rule registered in PROJECT.md 12-01, Codex R2 priority 2): d_b = S(MLP hybrid) - S(s0le) per probe
# variant x seed at 5.155 / 5.762; document-clustered one-sided exact sign-flip test (16 docs), Holm over the 4 variant x budget contrasts.
import json, itertools, numpy as np
R = {}
for x in map(json.loads, open('save/tangent/Qwen3-8B_screen.jsonl')): R[(x['dir'].rstrip('/').split('_')[-1], str(x['idx']))] = x
def signflip_p(d):   # one-sided H1: mean(d) < 0
    d = np.asarray(d); n = len(d); obs = d.mean(); signs = np.array(list(itertools.product([1, -1], repeat=n)))
    return float(((signs * np.abs(d)).mean(1) <= obs + 1e-15).mean()) if n <= 16 else None
PAIRS = {'5.155': (('s0le', '3'), ('finals', '7'), ('icswap', '1')), '5.762': (('s0le', '6'), ('finals', '13'), ('icswap', '5'))}
rows = []
for B, (s0, kn, hy) in PAIRS.items():
    for var in ('F_ISO', 'F_DAT', 'ISO', 'DAT'):
        for sd in (0, 1):
            k = var + str(sd); kd = ('per_doc_full' if var.startswith('F_') else 'per_doc'); kk = k.replace('F_', '').lower()
            dd = np.array(R[hy][kd][kk]) - np.array(R[s0][kd][kk]); p = signflip_p(dd)
            rows.append((B, var, sd, R[s0][k], R[kn][k], R[hy][k], R[hy][k] - R[s0][k], abs(R[s0][var + '0'] - R[s0][var + '1']), (dd < 0).mean(), p))
print('budget var seed | s0le knap hybrid | d=hyb-s0le | seed-gap(s0le) | docs with d<0 | one-sided p')
for r in rows: print(f'{r[0]} {r[1]:5s} s{r[2]} | {r[3]:.4f} {r[4]:.4f} {r[5]:.4f} | {r[6]:+.4f} | {r[7]:.4f} | {r[8]:.2f} | {r[9]:.2e}')
# registered rule: primary variants F_ISO, F_DAT; both seeds; Holm over 4 (variant x budget) using the larger p of the two seeds
prim = {}
for B in PAIRS:
    for var in ('F_ISO', 'F_DAT'):
        rr = [r for r in rows if r[0] == B and r[1] == var]; prim[(B, var)] = (all(r[6] < 0 for r in rr), max(r[9] for r in rr))
ps = sorted(prim.items(), key=lambda kv: kv[1][1]); m = len(ps); adj = {}; run = 0
for i, (k, (neg, p)) in enumerate(ps): run = max(run, min(1, (m - i) * p)); adj[k] = run
for var in ('F_ISO', 'F_DAT'):
    ok = all(prim[(B, var)][0] and adj[(B, var)] < 0.05 for B in PAIRS)
    print(f'{var}: ' + ' '.join(f'{B} d<0 both seeds {prim[(B, var)][0]} Holm p {adj[(B, var)]:.3g}' for B in PAIRS) + f' -> {"ADVANCES" if ok else "does not advance"}')
print('\nall configs (deployed-state F_ and local, seed 0; plus per-term local split):')
for key, x in sorted(R.items()):
    print(f'  {key[0]:6s} {key[1]:5s} {str(x.get("part") or ""):4s} {str(x.get("budget") or ""):6s} F_VAL {x["F_VAL"]:.4f} F_ISO0 {x["F_ISO0"]:.4f} F_DAT0 {x["F_DAT0"]:.4f} | VAL {x["VAL"]:.4f} ISO0 {x["ISO0"]:.4f} (up {x["ISO0_UP"]:.4f} gate {x["ISO0_GATE"]:.4f}) DAT0 {x["DAT0"]:.4f} (up {x["DAT0_UP"]:.4f} gate {x["DAT0_GATE"]:.4f}) FD0 {x["FD0"]:.4f}')
