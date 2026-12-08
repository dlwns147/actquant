"""Decision for metric B (PROJECT.md 11-09 19:12): V/K price balance of B = S + C vs S, per nat of real damage (single-layer removals).
PASS iff |log rB| < |log rS| with paired sequence-bootstrap CI upper of |log rB| - |log rS| < 0 on the documents in BOTH models."""
import json, sys
import numpy as np

rng = np.random.default_rng(0)
ok = {}
for m in sys.argv[1].split(','):
    R = [json.loads(l) for l in open(f'save/vattr/{m}_{sys.argv[2] if len(sys.argv) > 2 else "pathb"}.jsonl')]
    for side, pre in (('documents', 'gov:'), ('RULER', 'ruler:')):
        rows = [r for r in R if r['label'].startswith(pre)]
        if not rows:
            continue
        X = {k: np.array([r[k] for r in rows]) for k in ('TV', 'TK', 'SV', 'SK', 'CV', 'CK')}   # (n, L)
        def ratios(i, Lsel=slice(None)):
            s = {k: X[k][i][:, Lsel].sum() for k in X}
            rS = (s['SV'] / s['TV']) / (s['SK'] / s['TK']); rB = ((s['SV'] + s['CV']) / s['TV']) / ((s['SK'] + s['CK']) / s['TK'])
            return rS, rB
        n = len(rows); a = np.arange(n); rS, rB = ratios(a)
        d = [abs(np.log(b)) - abs(np.log(s)) for s, b in (ratios(rng.integers(0, n, n)) for _ in range(2000))]
        lo, hi = np.percentile(d, [2.5, 97.5])
        print(f'{m:24s} {side:9s} n={n:3d}  V/K price ratio  S {rS:.3f}  B {rB:.3f}   |log B|-|log S| {abs(np.log(rB))-abs(np.log(rS)):+.3f} [{lo:+.3f}, {hi:+.3f}]')
        L = X['TV'].shape[1]; e, l_ = slice(0, 8), slice(L - 8, L)
        for kx in ('V', 'K'):
            pS = lambda sl: X['S' + kx][:, sl].sum() / X['T' + kx][:, sl].sum()
            pB = lambda sl: (X['S' + kx][:, sl].sum() + X['C' + kx][:, sl].sum()) / X['T' + kx][:, sl].sum()
            print(f'      {kx}: price per nat early/late  S {pS(e)/pS(l_):7.1f}x   B {pB(e)/pB(l_):7.1f}x   content share of B {X["C"+kx].sum()/(X["S"+kx].sum()+X["C"+kx].sum()):.2f}')
        if side == 'documents':
            ok[m] = hi < 0
print('B', 'PASSES' if ok and all(ok.values()) and len(ok) == len(sys.argv[1].split(',')) else 'FAILS', ok)
