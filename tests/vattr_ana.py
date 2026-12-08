"""Registered rule for tests/vattr.py (PROJECT.md 11-09 12:42). R1: RULER / gov ratio of mean T_l, bootstrap CI lower > 1 at >= 4 of
the registered layers. R2: median over those layers of D_l / T_l on RULER >= 0.5. Usage: python tests/vattr_ana.py <jsonl> [layers]"""
import json, sys
import numpy as np
R = [json.loads(l) for l in open(sys.argv[1])]
LS = [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else '16,17,18,19,20,27').split(',')]
G = [r for r in R if r['label'].startswith('gov:')]; U = [r for r in R if r['label'].startswith('ruler:')]
# mode bw (PROJECT.md 11-09 17:01): price per nat c(l) = B / T against the path run's T (same sequences, same order). A form PASSES iff
# mean c over layers 24-31 / mean c over layers 0-7 lies in (1/3, 3) for V and for K, and the median over layers of c_V / c_K in [0.67, 1.5].
if R and 'BdV' in R[0]:
    Pp = [json.loads(l) for l in open(sys.argv[1].replace('_bw.jsonl', '_path.jsonl'))]
    for name, pre in (('documents', 'gov:'), ('RULER', 'ruler:')):
        b_ = [r for r in R if r['label'].startswith(pre)]; p_ = [r for r in Pp if r['label'].startswith(pre)][:len(b_)]
        if not b_ or len(p_) < len(b_):
            continue
        assert all(x['P'] == y['P'] and x['A'] == y['A'] and x['label'] == y['label'] for x, y in zip(b_, p_)), 'bw / path rows do not pair'
        TV = np.array([r['TV'] for r in p_]).mean(0); TK = np.array([r['TK'] for r in p_]).mean(0); SV = np.array([r['SV'] for r in p_]).mean(0); SK = np.array([r['SK'] for r in p_]).mean(0)
        nl = len(TV); lo, hi = list(range(0, 8)), list(range(nl - 8, nl))
        print(f'== bw, {name} (n={len(b_)})')
        for form, kv, kk in (('directional', 'BdV', 'BdK'), ('isotropic', 'BiV', 'BiK'), ('S (routing, reference)', None, None)):
            BV = np.array([r[kv] for r in b_]).mean(0) if kv else SV; BK = np.array([r[kk] for r in b_]).mean(0) if kk else SK
            cV, cK = BV / TV, BK / TK
            fV = cV[hi].mean() / cV[lo].mean(); fK = cK[hi].mean() / cK[lo].mean(); rr = np.median(cV / cK)
            ok = (1 / 3 < fV < 3) and (1 / 3 < fK < 3) and (0.67 <= rr <= 1.5)
            print(f'  {form:24s} late/early price per nat V {fV:6.3f}  K {fK:6.3f}  median c_V/c_K {rr:5.2f}' + (f'  -> {"PASS" if ok else "FAIL"}' if kv and name == 'documents' else ''))
            print('     c_V by layer: ' + ' '.join(f'{x:.3g}' for x in cV)); print('     c_K by layer: ' + ' '.join(f'{x:.3g}' for x in cK))
    sys.exit(0)

# mode path (PROJECT.md 11-09 15:52): U iff median over the registered layers of c_V / c_K < 0.5 with bootstrap CI upper < 1 (documents);
# routing share R_V = 1 - T_Vq / T_V (median over the registered layers), documents and RULER.
if R and 'TV' in R[0]:
    rng = np.random.default_rng(0); B = 4000
    def ar(rs, k): return np.array([r[k] for r in rs])
    for name, rs in (('documents', G), ('RULER', U)):
        if not rs:
            continue
        TV, TVq, TK, SV, SK = (ar(rs, k) for k in ('TV', 'TVq', 'TK', 'SV', 'SK'))
        print(f'== path, {name} (n={len(rs)})\nlayer   T_V       T_Vq      T_K       S_V      S_K     c_V/c_K  R_V')
        for l in range(TV.shape[1]):
            cv = SV[:, l].mean() / TV[:, l].mean(); ck = SK[:, l].mean() / TK[:, l].mean()
            print(f'{l:3d} {TV[:, l].mean():.3e} {TVq[:, l].mean():.3e} {TK[:, l].mean():.3e} {SV[:, l].mean():8.4f} {SK[:, l].mean():8.4f} {cv / ck:7.3f} {1 - TVq[:, l].mean() / TV[:, l].mean():6.2f}' + (' *' if l in LS else ''))
        ib = rng.integers(0, len(rs), (B, len(rs)))
        rat = np.median(np.stack([(SV[ib, l].mean(1) / TV[ib, l].mean(1)) / (SK[ib, l].mean(1) / TK[ib, l].mean(1)) for l in LS]), 0)
        med = np.median([(SV[:, l].mean() / TV[:, l].mean()) / (SK[:, l].mean() / TK[:, l].mean()) for l in LS])
        rv = np.median([1 - TVq[:, l].mean() / TV[:, l].mean() for l in LS])
        print(f'{name}: median c_V/c_K at registered layers {med:.3f} [{np.quantile(rat, 0.025):.3f}, {np.quantile(rat, 0.975):.3f}]' + (' -> U ' + ('YES' if med < 0.5 and np.quantile(rat, 0.975) < 1 else 'NO') if name == 'documents' else '') + f';  R_V median {rv:.2f}')
    sys.exit(0)

gT, uT = np.array([r['T'] for r in G]), np.array([r['T'] for r in U]); gD, uD = np.array([r['D'] for r in G]), np.array([r['D'] for r in U])
rng = np.random.default_rng(0); B = 4000
ig = rng.integers(0, len(G), (B, len(G))); iu = rng.integers(0, len(U), (B, len(U)))
print(f'gov n={len(G)} ruler n={len(U)}  (mean answer length gov {np.mean([r["A"] for r in G]):.0f}, ruler {np.mean([r["A"] for r in U]):.1f}; teacher entropy gov {np.mean([r["H0"] for r in G]):.3f}, ruler {np.mean([r["H0"] for r in U]):.3f})')
print('layer   T gov     T ruler   ratio [95% CI]        D/T gov  D/T ruler')
hit = 0
for l in range(gT.shape[1]):
    rb = uT[iu, l].mean(1) / np.maximum(gT[ig, l].mean(1), 1e-12); lo, hi = np.quantile(rb, [0.025, 0.975])
    rr = uT[:, l].mean() / max(gT[:, l].mean(), 1e-12)
    if l in LS and lo > 1: hit += 1
    print(f'{l:3d} {gT[:, l].mean():.3e} {uT[:, l].mean():.3e} {rr:6.2f} [{lo:5.2f},{hi:6.2f}] {gD[:, l].mean() / max(gT[:, l].mean(), 1e-12):7.2f} {uD[:, l].mean() / max(uT[:, l].mean(), 1e-12):7.2f}' + (' *' if l in LS else ''))
dt = np.median([uD[:, l].mean() / max(uT[:, l].mean(), 1e-12) for l in LS])
print(f'R1: CI lower > 1 at {hit}/{len(LS)} -> ' + ('YES' if hit >= 4 else 'NO') + f';  R2: median D/T on RULER at registered layers {dt:.2f} -> ' + ('YES' if dt >= 0.5 else 'NO'))
for t in sorted({r['label'] for r in U}):
    x = np.array([r['T'] for r in U if r['label'] == t]); print(f'  {t[6:]:16s} T at registered layers ' + ' '.join(f'{x[:, l].mean():.2e}' for l in LS))
