"""E-0166 step 1: 4 random heads per layer (seed 166) + 5 feedback heads reported apart; 48/48 fit/score split (seed 166). Written before any result."""
import numpy as np, json, hashlib
rng = np.random.default_rng(166)
samp = [(l, int(h)) for l in range(24) for h in sorted(rng.choice(32, 4, replace=False))]
fb = [(19, 14), (19, 15), (22, 12), (22, 16), (22, 17)]
perm = rng.permutation(96); fit = sorted(int(i) for i in perm[:48]); score = sorted(int(i) for i in perm[48:])
d = dict(seed=166, sampled=samp, feedback=fb, fit_idx=fit, score_idx=score, widths=[2, 3, 4, 6, 8])
s = json.dumps(d, sort_keys=True); d['sha256'] = hashlib.sha256(s.encode()).hexdigest()
json.dump(d, open('results/data/heads166.json', 'w'), indent=1); print(d['sha256'], len(samp), sum(1 for x in fb if x in samp), 'feedback heads also in the sample')
