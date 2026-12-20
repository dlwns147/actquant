"""E-0177 p1 analysis (frozen in LOCK177.json before any verdict row). Input: scored rows (score177.py), manifests for strata. numpy only.
Unit = item (mean over the two seeds of the row indicator). Inference = item-clustered paired bootstrap (B=4000, rng 177), sup-t simultaneous 95% band over the family {9 contrasts x {accuracy, cap rate, finished accuracy}} per (task, stratum).
Caps: 7 MB (g7n GGA+PW rule native, d7n/d7q Eq. 8 DP DB7 nearest/quad), 9,108,064 B (st91 STEP+PW native, d91n/d91q), 10,911,744 B (pc109 PACE-4/8 fp32 scales native, d109n/d109q).
Contrasts (difference = DP minus native, or quad minus nearest): per cap  DPn-native, DPq-native, DPq-DPn.  Finished accuracy = mean value over rows that did not hit the cap (item-clustered ratio of sums).
Strata: all; MATH manifest bin (a0_len bin: <2K? as in the manifest 'bin' field); Zebra manifest 'subject' (grid). Prediction check: DP-native MATH accuracy difference in [7, 20] points at each cap.
usage: python analyze177.py scored.jsonl math_manifest.json zebra_manifest.json out_prefix"""
import json, sys, collections
import numpy as np
f, mf, zf, pre = sys.argv[1:5]; R = [json.loads(l) for l in open(f) if l.strip()]
CAPS = {'7MB': ('g7n', 'd7n', 'd7q'), '9.1MB': ('st91', 'd91n', 'd91q'), '10.9MB': ('pc109', 'd109n', 'd109q')}
CON = []
for c, (nat, dn, dq) in CAPS.items(): CON += [(f'{c}: DPn-native', dn, nat), (f'{c}: DPq-native', dq, nat), (f'{c}: DPq-DPn', dq, dn)]
ARMS = sorted({a for _, a, b in CON for a in (a, b)} | {b for _, a, b in CON}); B = 4000; rng = np.random.default_rng(177)
strat = {'math': {x['id']: x.get('bin', '?') for x in json.load(open(mf))}, 'zebra': {x['id']: x.get('subject', '?') for x in json.load(open(zf))}}
def build(task):
    d = collections.defaultdict(dict)
    for r in R:
        if r['task'] == task: d[r['id']][(r['arm'], r['seed'])] = r
    seeds = sorted({s for v in d.values() for (_, s) in v}); ids = sorted(i for i, v in d.items() if all((a, s) in v for a in ARMS for s in seeds))
    return d, seeds, ids
def mats(d, seeds, ids):
    acc = {a: np.array([[d[i][(a, s)]['value'] for s in seeds] for i in ids]) for a in ARMS}; cap = {a: np.array([[float(d[i][(a, s)]['hit_cap']) for s in seeds] for i in ids]) for a in ARMS}
    return acc, cap
def metric(acc, cap, a, ix):  # -> accuracy, cap rate, finished accuracy
    A = acc[a][ix]; C = cap[a][ix]; fin = (1 - C)
    return np.array([A.mean(), C.mean(), (A * fin).sum() / max(fin.sum(), 1e-9)])
def stat(acc, cap, ix):
    m = {a: metric(acc, cap, a, ix) for a in ARMS}; return np.array([m[a] - m[b] for _, a, b in CON]).reshape(-1)
lines = []
for task in ('math', 'zebra'):
    d, seeds, ids = build(task)
    if not ids: lines.append(f'## {task}: no complete items'); continue
    acc, cap = mats(d, seeds, ids); st = np.array([strat[task].get(i, '?') for i in ids])
    for sname in ['all'] + sorted(set(st)):
        sel = np.arange(len(ids)) if sname == 'all' else np.where(st == sname)[0]
        if len(sel) < 20: continue
        est = stat(acc, cap, sel); bs = np.array([stat(acc, cap, sel[rng.integers(0, len(sel), len(sel))]) for _ in range(B)]); se = bs.std(0) + 1e-12
        crit = np.quantile(np.abs((bs - bs.mean(0)) / se).max(1), 0.95); lo = est - crit * se; hi = est + crit * se
        lines.append(f'### {task} stratum {sname} (n items {len(sel)}, seeds {seeds}, sup-t crit {crit:.2f})'); lines.append('| contrast | metric | diff (pts) | simultaneous 95% |'); lines.append('|---|---|---|---|')
        k = 0
        for name, a, b in CON:
            for mn in ('accuracy', 'cap rate', 'finished acc'):
                lines.append(f'| {name} | {mn} | {100 * est[k]:+.2f} | [{100 * lo[k]:+.2f}, {100 * hi[k]:+.2f}] |'); k += 1
        if sname == 'all':
            lines.append(''); lines.append('arm levels (accuracy / cap rate / finished acc, %): ' + '; '.join(f"{a} " + '/'.join(f'{100 * v:.1f}' for v in metric(acc, cap, a, sel)) for a in ARMS))
open(pre + '.md', 'w').write('\n'.join(lines) + '\n'); print('\n'.join(lines[:60]))
