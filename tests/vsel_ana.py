"""Decision for the pruner channel-choice check (PROJECT.md 11-09 18:07): dropped share of read energy under alternative V choices
over ThinK's (k=32, mean over layers), sequence bootstrap. IMPROVES iff RULER CI upper < 0.80 AND documents CI upper < 1.05, both models."""
import json, sys
import numpy as np

K = int(sys.argv[2]) if len(sys.argv) > 2 else 32
rng = np.random.default_rng(0)
res = {}
for m in sys.argv[1].split(','):
    R = [json.loads(l) for l in open(f'save/vattr/{m}_sel.jsonl')]
    for side, pre in (('documents', 'gov:'), ('RULER', 'ruler:')):
        rows = [r for r in R if r['label'].startswith(pre)]
        base = np.array([np.mean(r[f'V{K}']) for r in rows])
        orc = np.array([np.mean(r[f'V{K}_or']) for r in rows])
        for nm in ('all', 'norm', 'acc', 'or'):
            a = np.array([np.mean(r[f'V{K}_{nm}']) for r in rows])
            bs = [a[i].sum() / base[i].sum() for i in (rng.integers(0, len(a), len(a)) for _ in range(2000))]
            res[m, side, nm] = (a.sum() / base.sum(), *np.percentile(bs, [2.5, 97.5]))
            print(f'{m:24s} {side:9s} {nm:5s} n={len(a):3d} ratio {res[m, side, nm][0]:.3f} [{res[m, side, nm][1]:.3f}, {res[m, side, nm][2]:.3f}]')
        # per-layer ratio for the attention-weighted choice (where it helps)
        L = np.array([r[f'V{K}_acc'] for r in rows]).sum(0) / np.array([r[f'V{K}'] for r in rows]).sum(0)
        print('   acc per layer', ' '.join(f'{x:.2f}' for x in L))
ms = sys.argv[1].split(',')
for nm in ('all', 'norm', 'acc'):
    ok = all(res[m, 'RULER', nm][2] < 0.80 and res[m, 'documents', nm][2] < 1.05 for m in ms)
    print(f'{nm}: {"IMPROVES" if ok else "does not improve"}')
