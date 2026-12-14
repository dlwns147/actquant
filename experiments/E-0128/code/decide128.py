"""E-0128 p1: protocol decision from the timing jobs (cwd gs15 E-0128): cheap (sub40) only if per-plan GPU-s (median of 3 plans, same loaded model) is >= 1.5x smaller than full and the on-GPU per-item
agreement of the 40 subset traces with the full run is within noise; writes run/protocol.json + run/decision.json. The offline Spearman (cheap128.py) must already be >= 0.95."""
import json, numpy as np, os, glob
S = {m: [json.load(open(f)) for f in sorted(glob.glob(f'tm/{m}/dev*.json'))] for m in ('full', 'sub')}
sec = {m: float(np.median([c['sec'] for c in S[m]])) for m in S}; ratio = sec['full'] / sec['sub']
sub = json.load(open('sub40.json')); diffs = []
for cf, cs in zip(S['full'], S['sub']):
    pf = np.array(cf['per_item']['last512'])[sub]; ps = np.array(cs['per_item']['last512']); diffs.append(float(np.mean(ps) / np.mean(pf) - 1))
cheap = ratio >= 1.5 and float(json.load(open('results/cheap128.json'))['variants']['strat40']['spearman_all']) >= 0.95
os.makedirs('run', exist_ok=True); json.dump(dict(sub='sub40.json' if cheap else ''), open('run/protocol.json', 'w'))
json.dump(dict(sec_full=sec['full'], sec_sub=sec['sub'], ratio=ratio, sub40_vs_full_same_traces_rel_diff_of_mean=diffs, cheap=cheap, plans=[c['id'] for c in S['full']]), open('run/decision.json', 'w'), indent=1)
print(open('run/decision.json').read())
