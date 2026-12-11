"""p4 analysis (descriptive, not part of the locked verdict). Adds arm kv4norot_pace (engine93hq, awqclipstd W4, KIVI-4, no rotation, PACE48 state) to the p2 kv4 family table.
Contrasts (paired, items finished in EVERY arm that has rows; n printed; an unfinished arm biases toward short finishers):
  STATE codec (engine):  kv4norot_pace - kv4norot      (fp32 state -> PACE48; path, weights, KV, rotation fixed)
  PATH at PACE48 state:  kv4norot_pace - p1            (HF generate -> engine; both PACE48 state, no rotation, same weights)
Scoring = E-0087 finalize87.score at cap 32768; paired bootstrap 95% CI (10000 resamples, seed 0). Writes results/p4/p4_table.md."""
import json, glob, sys, os, collections
import numpy as np
sys.path.insert(0, '/SSD/actquant_rloop/work/rloop/experiments/E-0087/code')
from finalize87 import score
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(os.environ['M4B']); A = '/SSD/actquant_rloop'
S = {'E90 kv4 (AWQ-only, no rot, HF, PACE48)': glob.glob(f'{A}/E-0090/raw/kv4_s?.jsonl'), 'p1 kv4 (awqclipstd, no rot, HF, PACE48)': glob.glob(f'{A}/E-0096/p1/raw/kv4_s?.jsonl'),
     'p2 kv4norot (engine, fp32 state)': glob.glob(f'{A}/E-0096/p2/raw/kv4_s?.jsonl'), 'p4 kv4norot_pace (engine, PACE48 state)': glob.glob(f'{A}/E-0096/p4/raw/kv4_pace_s?.jsonl'),
     'E96 kv4 (engine, rot, fp32 state)': [f'{A}/E-0096/raw/kv4.jsonl']}
R = {}
for k, fs in S.items():
    d = {}
    for f in fs:
        if os.path.exists(f):
            for l in open(f):
                x = json.loads(l); r = score(x, 32768, tok)
                d[x['id']] = dict(acc=int(r['correct']), cap=int(r['hit_cap']), fin=int(r['ftype'] in ('correct', 'wrong_answer')), n=x['n_tokens'], ft=r['ftype'], lvl=x['level'], subj=x['subject'], g=x['gen_ids'])
    R[k] = d
K = list(S); e90, p1, p2, p4, e96 = K; rng = np.random.default_rng(0)
def ci(z):
    z = np.asarray(z, float); bs = rng.integers(0, len(z), (10000, len(z))); m = z[bs].mean(1); return z.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)
def pair(a, b, key, ids, scale=100, fmt='{:+.1f}'):
    if not ids: return 'no common items'
    m, lo, hi = ci([R[a][i][key] - R[b][i][key] for i in ids]); return f'{fmt.format(scale*m)} [{fmt.format(scale*lo)}, {fmt.format(scale*hi)}]'
def row(k, ids):
    v = [R[k][i] for i in ids]; fin = [x['acc'] for x in v if x['fin']]
    return f"| {k} | {len(v)} | {100*np.mean([x['acc'] for x in v]):.1f} | {100*np.mean([x['cap'] for x in v]):.1f} | {100*np.mean(fin) if fin else float('nan'):.1f} (n={len(fin)}) | {np.mean([x['n'] for x in v]):.0f} |"
HD = ['| arm | n | acc | cap rate | finished acc (post-treatment) | mean tokens |', '|---|---|---|---|---|---|']
have = [k for k in K if R[k]]; common = sorted(set.intersection(*[set(R[k]) for k in have]))
out = ['# p4 (descriptive, not part of the locked verdict). cap 32,768.', '', f'Arms with rows: ' + ', '.join(f'{k} ({len(R[k])})' for k in have) + f'. Items finished in every arm: n = {len(common)}.', '', *HD]
for k in have: out.append(row(k, common))
def table(title, pairs):
    o = ['', f'### {title}', '', '| contrast | n | acc | cap rate | tokens |', '|---|---|---|---|---|']
    for a, b, t in pairs:
        ids = sorted(set(R[a]) & set(R[b])) if (R[a] and R[b]) else []
        o.append(f"| {t} | {len(ids)} | {pair(a, b, 'acc', ids)} | {pair(a, b, 'cap', ids)} | {pair(a, b, 'n', ids, 1, '{:+.0f}')} |" if ids else f'| {t} | 0 | (no common items) | | |')
    return o
P = [(p4, p2, 'STATE codec (engine): kv4norot_pace - kv4norot'), (p4, p1, 'PATH at PACE48 state: kv4norot_pace - p1'), (p2, p1, '(p2 table) PATH incl. state: kv4norot - p1'), (p4, e96, 'kv4norot_pace - E96 kv4 (state + rotation)')]
out += table('Contrasts, each on the items finished in BOTH arms of the pair', P)
if common:
    out += ['', f'### Contrasts on the common set (n = {len(common)})', '', '| contrast | acc | cap rate | tokens |', '|---|---|---|---|']
    for a, b, t in P:
        if R[a] and R[b]: out.append(f"| {t} | {pair(a, b, 'acc', common)} | {pair(a, b, 'cap', common)} | {pair(a, b, 'n', common, 1, '{:+.0f}')} |")
out += ['', '### By level (acc %, n; common items)', '', '| arm | ' + ' | '.join(f'L{i}' for i in range(1, 6)) + ' |', '|---|' + '---|' * 5]
for k in have:
    r_ = []
    for i in range(1, 6):
        v = [R[k][j]['acc'] for j in common if R[k][j]['lvl'] == f'Level {i}']; r_.append(f'{100*np.mean(v):.0f} (n={len(v)})' if v else '-')
    out.append(f'| {k} | ' + ' | '.join(r_) + ' |')
out += ['', '### By subject (acc %, n; common items)', '']
subs = sorted({R[have[0]][j]['subj'] for j in common})
out += ['| arm | ' + ' | '.join(subs) + ' |', '|---|' + '---|' * len(subs)]
for k in have: out.append(f'| {k} | ' + ' | '.join((lambda v: f'{100*np.mean(v):.0f} (n={len(v)})' if v else '-')([R[k][j]['acc'] for j in common if R[k][j]['subj'] == s]) for s in subs) + ' |')
out += ['', '### Failure types (common items)', ''] + [f'- {k}: ' + str(dict(collections.Counter(R[k][i]['ft'] for i in common))) for k in have]
if R[p4] and R[p2]:
    ids = sorted(set(R[p4]) & set(R[p2])); fd = []
    for i in ids:
        a_, b_ = R[p4][i]['g'], R[p2][i]['g']; m = min(len(a_), len(b_)); fd.append(next((t for t in range(m) if a_[t] != b_[t]), m))
    if ids: out += ['', f'First differing generated token, kv4norot_pace vs kv4norot (n = {len(ids)}): median {np.median(fd):.0f}, 10% {np.percentile(fd, 10):.0f}, 90% {np.percentile(fd, 90):.0f}']
out += ['', '### Arms on all their own rows (not paired; early-finisher bias for unfinished arms)', '', *HD] + [row(k, list(R[k])) for k in have]
os.makedirs('/SSD/actquant_rloop/work/rloop/experiments/E-0096/results/p4', exist_ok=True)
open('/SSD/actquant_rloop/work/rloop/experiments/E-0096/results/p4/p4_table.md', 'w').write('\n'.join(out) + '\n'); print('\n'.join(out))
