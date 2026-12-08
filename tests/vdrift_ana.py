"""Registered rule for tests/vdrift.py (PROJECT.md 11-09 08:25): RULER minus gov_report share of read-time energy in the
ThinK-dropped channels, per layer, sequence-bootstrap CI. Usage: python tests/vdrift_ana.py <jsonl> [k=32] [layers 16,17,18,19,20,27]"""
import json, sys
import numpy as np
f = sys.argv[1]; k = int(sys.argv[2]) if len(sys.argv) > 2 else 32
LS = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else '16,17,18,19,20,27').split(',')]
R = [json.loads(l) for l in open(f)]
gov = [r for r in R if r['label'].startswith('gov:')]; rul = [r for r in R if r['label'].startswith('ruler:')]
rng = np.random.default_rng(0)
def boot(a, b, B=4000):
    ia = rng.integers(0, len(a), (B, len(a))); ib = rng.integers(0, len(b), (B, len(b)))
    d = a[ia].mean(1) - b[ib].mean(1); return a.mean() - b.mean(), np.quantile(d, 0.025), np.quantile(d, 0.975)
for side in ('V', 'K'):
    G = np.array([r[f'{side}{k}'] for r in gov]); U = np.array([r[f'{side}{k}'] for r in rul])
    Go = np.array([r[f'{side}{k}_or'] for r in gov]).mean(0); Uo = np.array([r[f'{side}{k}_or'] for r in rul]).mean(0)
    nl = G.shape[1]; hit = 0
    print(f'== {side} k={k}  gov n={len(G)}  ruler n={len(U)}')
    print('layer  gov  ruler  (ruler-gov) [95% CI]  oracle gov/ruler  ratio')
    for l in range(nl):
        d, lo, hi = boot(U[:, l], G[:, l])
        tag = ' *' if l in LS else ''
        if l in LS and lo > 0: hit += 1
        print(f'{l:3d} {G[:, l].mean():.4f} {U[:, l].mean():.4f} {d:+.4f} [{lo:+.4f},{hi:+.4f}] {Go[l]:.4f}/{Uo[l]:.4f} {U[:, l].mean() / max(G[:, l].mean(), 1e-9):.2f}{tag}')
    print(f'{side}: CI lower > 0 at {hit}/{len(LS)} registered layers -> ' + ('CONFIRMED' if hit >= 4 else 'NOT CONFIRMED'))
    tasks = sorted({r['label'] for r in rul})
    print('per task, mean over layers:', ' '.join(f"{t[6:]}={np.array([r[f'{side}{k}'] for r in rul if r['label'] == t]).mean():.4f}" for t in tasks), f'gov={G.mean():.4f}')
