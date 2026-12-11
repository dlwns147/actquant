"""p2 analysis (descriptive, not part of the locked verdict). Writes results/p2/p2_table.md.
Part A  fp: E-0096 fp (batch-invariant engine) vs E-0090 fp (HF generate), same 200 items: acc, cap rate, mean tokens, paired bootstrap 95% CI, first token position where the two generated sequences differ.
Part B  kv4 family: E90 kv4 (AWQ-only, no rot, HF), p1 kv4 (awqclipstd, no rot, HF), p2 kv4norot (awqclipstd, no rot, engine93hq), E96 kv4 (awqclipstd, rot, engine93hq).
        Contrasts: p1 -> kv4norot = path (HF -> engine) at fixed no-rotation; kv4norot -> E96 kv4 = rotation on the engine; p1 -> E96 kv4 = both.
        ONLY items finished in EVERY kv4-family arm that has rows (n printed); an unfinished arm (rows so far = early, short finishers) therefore shrinks n and the contrasts on it are biased toward short items.
Scoring = E-0087 finalize87.score at cap 32768. Paired bootstrap 95% CI (10000 resamples, seed 0)."""
import json, glob, sys, os, collections
import numpy as np
sys.path.insert(0, '/SSD/actquant_rloop/work/rloop/experiments/E-0087/code')
from finalize87 import score
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(os.environ['M4B'])
A = '/SSD/actquant_rloop'
S = {'E90 fp (HF)': glob.glob(f'{A}/E-0090/raw/fp_s?.jsonl'), 'E96 fp (engine)': [f'{A}/E-0096/raw/fp.jsonl'],
     'E90 kv4 (AWQ-only, no rot, HF)': glob.glob(f'{A}/E-0090/raw/kv4_s?.jsonl'), 'p1 kv4 (awqclipstd, no rot, HF)': glob.glob(f'{A}/E-0096/p1/raw/kv4_s?.jsonl'),
     'p2 kv4norot (awqclipstd, no rot, engine)': glob.glob(f'{A}/E-0096/p2/raw/kv4_s?.jsonl'), 'E96 kv4 (awqclipstd, rot, engine)': [f'{A}/E-0096/raw/kv4.jsonl']}
R, G = {}, {}
for k, fs in S.items():
    d = {}
    for f in fs:
        if not os.path.exists(f): continue
        for l in open(f):
            x = json.loads(l); r = score(x, 32768, tok)
            d[x['id']] = dict(acc=int(r['correct']), cap=int(r['hit_cap']), fin=int(r['ftype'] in ('correct', 'wrong_answer')), n=x['n_tokens'], ft=r['ftype'], lvl=x['level'], subj=x['subject'])
            G[(k, x['id'])] = x['gen_ids']
    R[k] = d
rng = np.random.default_rng(0)
def ci(z):
    z = np.asarray(z, float); bs = rng.integers(0, len(z), (10000, len(z))); m = z[bs].mean(1); return z.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)
def pair(a, b, key, ids, scale=100, fmt='{:+.1f}'):
    if not ids: return 'no common items'
    m, lo, hi = ci([R[a][i][key] - R[b][i][key] for i in ids]); return f'{fmt.format(scale*m)} [{fmt.format(scale*lo)}, {fmt.format(scale*hi)}]'
def row(k, ids):
    v = [R[k][i] for i in ids]; fin = [x['acc'] for x in v if x['fin']]
    return f"| {k} | {len(v)} | {100*np.mean([x['acc'] for x in v]):.1f} | {100*np.mean([x['cap'] for x in v]):.1f} | {100*np.mean(fin) if fin else float('nan'):.1f} (n={len(fin)}) | {np.mean([x['n'] for x in v]):.0f} |"
HD = ['| arm | n | acc | cap rate | finished acc (post-treatment) | mean tokens |', '|---|---|---|---|---|---|']
out = ['# p2 (descriptive, not part of the locked verdict). cap 32,768.', '', '## A. fp: E-0096 engine vs E-0090 HF generate (all items each arm has; contrasts on common items)', '', *HD]
fa, fb = 'E96 fp (engine)', 'E90 fp (HF)'
for k in (fb, fa):
    if R[k]: out.append(row(k, list(R[k])))
ids = sorted(set(R[fa]) & set(R[fb]))
out += ['', f'Paired E96 fp - E90 fp, n = {len(ids)} common items (95% bootstrap CI):', '', f"- acc (points): {pair(fa, fb, 'acc', ids)}", f"- cap rate (points): {pair(fa, fb, 'cap', ids)}",
        f"- mean tokens: {pair(fa, fb, 'n', ids, 1, '{:+.0f}')}"]
if ids:
    fd = []
    for i in ids:
        a_, b_ = G[(fa, i)], G[(fb, i)]; m = min(len(a_), len(b_)); j = next((t for t in range(m) if a_[t] != b_[t]), m); fd.append((j, j == m and len(a_) == len(b_)))
    js = np.array([j for j, _ in fd]); out += [f'- identical full sequences: {sum(s for _, s in fd)} / {len(ids)}; first differing token position: median {np.median(js):.0f}, 10% {np.percentile(js,10):.0f}, 90% {np.percentile(js,90):.0f}']
    both = [i for i in ids if R[fa][i]['acc'] != R[fb][i]['acc']]; out.append(f'- items where the correctness differs: {len(both)} (E96 right & E90 wrong: {sum(R[fa][i]["acc"] > R[fb][i]["acc"] for i in both)}, E96 wrong & E90 right: {sum(R[fa][i]["acc"] < R[fb][i]["acc"] for i in both)})')
fam = [k for k in S if 'kv4' in k]; have = [k for k in fam if R[k]]
common = sorted(set.intersection(*[set(R[k]) for k in have]))
out += ['', '## B. kv4 family on items finished in every arm that has rows', '', f'Arms with rows: ' + ', '.join(f"{k} ({len(R[k])})" for k in have) + f'. Common items n = {len(common)}.', '', *HD]
for k in have: out.append(row(k, common))
e90, p1, nr, e96 = fam
out += ['', '### Paired contrasts (points, 95% bootstrap CI), n = common items', '', '| contrast | acc | cap rate | tokens |', '|---|---|---|---|']
for a, b, t in [(p1, e90, 'p1 - E90: weights (AWQ-only -> awqclipstd), HF, no rot'), (nr, p1, 'kv4norot - p1: PATH (HF generate -> engine), no rot, same weights'), (e96, nr, 'E96 kv4 - kv4norot: ROTATION on the engine'), (e96, p1, 'E96 kv4 - p1: path + rotation')]:
    if a in have and b in have: out.append(f"| {t} | {pair(a, b, 'acc', common)} | {pair(a, b, 'cap', common)} | {pair(a, b, 'n', common, 1, '{:+.0f}')} |")
    else: out.append(f'| {t} | (arm has no rows yet) | | |')
out += ['', f'### By level (acc %, n; common items)', '', '| arm | ' + ' | '.join(f'L{i}' for i in range(1, 6)) + ' |', '|---|' + '---|' * 5]
for k in have:
    r_ = []
    for i in range(1, 6):
        v = [R[k][j]['acc'] for j in common if R[k][j]['lvl'] == f'Level {i}']; r_.append(f'{100*np.mean(v):.0f} (n={len(v)})' if v else '-')
    out.append(f'| {k} | ' + ' | '.join(r_) + ' |')
out += ['', '### Failure types (common items)', '']
for k in have: out.append(f'- {k}: ' + str(dict(collections.Counter(R[k][i]['ft'] for i in common))))
out += ['', '### Arms on all their own rows (not paired; early-finisher bias for unfinished arms)', '', *HD]
for k in have: out.append(row(k, list(R[k])))
os.makedirs('/SSD/actquant_rloop/work/rloop/experiments/E-0096/results/p2', exist_ok=True)
open('/SSD/actquant_rloop/work/rloop/experiments/E-0096/results/p2/p2_table.md', 'w').write('\n'.join(out) + '\n'); print('\n'.join(out))
