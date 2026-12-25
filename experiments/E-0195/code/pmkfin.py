"""PM-KVQ's integer program with its own widths {2, 4} (qtopics' sensitivities, pmk_sens.py): final width of each layer at a budget. usage: pmkfin.py FILE.."""
import json, sys, itertools, numpy as np
PB = {4: 139264, 2: 73728}; H = 260
for f in sys.argv[1:]:
    R = [json.loads(l) for l in open(f)]
    for st in sorted({r['start'] for r in R}):
        for part in ('own', 'ctx'):
            S = np.mean([np.array(r[part]['K']) + np.array(r[part]['V']) for r in R if r['start'] == st], 0)      # [layer, width 2 3 4]
            if not S.any(): continue
            for bud in (159.2, 185): C = [(sum(S[j, 0 if w == 2 else 2] for j, w in enumerate(c)), c, 4.194304 + 259 * sum(PB[w] for w in c) / 1e6) for c in itertools.product((2, 4), repeat=8)]; o = min(x for x in C if x[2] <= bud); print(f.split('/')[-1], 'start', st, part, len(R), bud, o[1], round(o[2], 1), 'MB | gain of 4 bit by layer', (S[:, 0] - S[:, 2]).round(4).tolist())
