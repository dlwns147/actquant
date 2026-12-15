"""E-0132 p1 Step 1 (CPU): length-integrated (eviction-priced) lookup on the E-0128 v1 DP front.
price(p) = cost_v1(p) + c * mean_L max(0, L - L_M(p)),  L_M(p) = (M - f3 - RING - QRING - STAGE)/f2 (tokens held before eviction), L ~ dev output lengths.
c = JSD-equivalent per evicted token (linear proxy; swept). usage: python3 k2_lookup.py"""
import sys, os, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); E8 = os.path.join(HERE, '..', '..', 'E-0128')
sys.path.insert(0, os.path.join(E8, 'code')); import enc128 as E
E.set_ring(os.path.join(E8, 'code', 'reservation.json'))
fr = np.load(os.path.join(E8, 'results/dp/v1/front.npz')); f2, f3, cost, S, b = fr['f2'].astype(float), fr['f3'].astype(float), fr['cost'], fr['S'], fr['b']
Ls = np.array(json.load(open(os.path.join(E8, 'results/lens120.json'))), float)
FIX = E.RING + E.QRING + E.STAGE
SCR = 2260.0   # SnapKV score scratch B/token, fitted so K3-S20@128/160 reproduces E-0121 B_b 10,446 / 14,041
def LM(M, f2, f3): return (M * 1e6 - f3 - FIX) / (f2 + SCR)
def ev(M, f2, f3, Ls=Ls):
    lm = LM(M, f2, f3)[:, None]; return np.maximum(0, Ls[None, :] - lm).mean(1)
# reference cells (f2 B/tok, f3 B). S30 f3 = estimate (S20 f3 + 10 MB), PK432 = progressive KV, represented by K3 f2 only for the ledger
REF = {'K3-S20': (6656, 23.34e6), 'K3-S30': (6656, 33.34e6), 'K3-fp32': (6656, 51.51e6)}
out = {}
for M in (96, 128, 160, 192):
    tot = fr['f3'] + FIX + 128 * np.ceil(1 / 128) * 0  # placeholder not used
    # feasibility: at least the cap ledger at L=512 (anything is allowed to evict later); require L_M >= 1024 (prompt+safety)
    lm = LM(M, f2, f3); ok = lm >= 1024
    e = np.zeros(len(cost)); e[ok] = ev(M, f2[ok], f3[ok])
    res = {}
    for c in (0, 1e-9, 3e-9, 1e-8, 3e-8, 1e-7, 3e-7, 1e-6, 1e-5):
        pr = np.where(ok, cost + c * e, np.inf); i = int(np.argmin(pr))
        res[c] = dict(i=i, S=int(S[i]), f2=int(f2[i]), f3=float(f3[i]) / 1e6, LM=float(lm[i]), ev=float(e[i]), cost=float(cost[i]), price=float(pr[i]))
    # design-length (p3h) picks for reference
    # design-length lookups (p3h picks): best cost s.t. L_M >= L
    for Ld in (8192, 16384):
        ok2 = ok & (lm >= Ld)
        if ok2.any():
            j = int(np.argmin(np.where(ok2, cost, np.inf))); res[f'design{Ld}'] = dict(i=j, S=int(S[j]), f2=int(f2[j]), f3=float(f3[j]) / 1e6, LM=float(lm[j]), ev=float(e[j]), cost=float(cost[j]), price=float(cost[j]))
    out[M] = res
    print(f'--- cap {M} MB')
    for c, r in res.items(): print(f"c={c if isinstance(c,str) else format(c,'g')}: f2={r['f2']} f3={r['f3']:.2f}MB L_M={r['LM']:.0f} mean evicted/item={r['ev']:.0f} v1cost={r['cost']:.2e}")
    print('refs: ' + '; '.join(f"{n}: L_M={LM(M, *v):.0f} ev={ev(M, np.array([v[0]], float), np.array([v[1]], float))[0]:.0f}" for n, v in REF.items()))
json.dump({str(k): {str(c): r for c, r in v.items()} for k, v in out.items()}, open(os.path.join(HERE, '..', 'results', 'k2_lookup.json'), 'w'), indent=1)

# ---- comparison table: picks vs reference cells and p3h picks (bytes / L_M / evicted tokens) ----
picks = json.load(open(os.path.join(E8, 'results/dp/v1/picks.json')))
P3H = {96: '96_8192', 128: '128_16384', 160: '160_16384', 192: '192_16384'}
PK = {96: 4697, 128: 13657, 160: 18393, 192: 25000}   # E-0121 B_b of PK432-S20 (96 MB: PK432-fp32 value; S20 not tabulated, upper-bound proxy)
lines = ['| cap | row | f2 B/tok (KV avg bits=(f2-512)/128/64*... ) | state MB | L_M tok | mean evicted/item | v1 cost |', '|---|---|---|---|---|---|---|']
tab = {}
for M in (96, 128, 160, 192):
    i = picks[P3H[M]]; lm = float(LM(M, f2[i:i+1], f3[i:i+1])[0]); evi = float(ev(M, f2[i:i+1], f3[i:i+1])[0])
    rows = {'p3h pick': (int(f2[i]), f3[i] / 1e6, lm, evi, cost[i])}
    for n, (a, bb) in REF.items(): rows[n] = (a, bb / 1e6, float(LM(M, a, bb)), float(ev(M, np.array([a], float), np.array([bb], float))[0]), float('nan'))
    lmk = PK[M]; rows['PK432-S20 (B_b)'] = (None, 23.34, lmk, float(np.maximum(0, Ls - lmk).mean()), float('nan'))
    for c in (1e-7, 3e-7, 1e-6):
        r = out[M][c]; rows[f'K2 c={c:g}'] = (r['f2'], r['f3'], r['LM'], r['ev'], r['cost'])
    tab[M] = rows
    for n, v in rows.items(): lines.append(f'| {M} | {n} | {v[0]} | {v[1]:.2f} | {v[2]:.0f} | {v[3]:.0f} | {v[4]:.2e} |')
open(os.path.join(HERE, '..', 'results', 'k2_table.md'), 'w').write('\n'.join(lines) + '\n'); print('\n'.join(lines))
