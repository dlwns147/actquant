"""E-0136 p2 analysis. usage: ana136p2.py <dir with p2/*_s128.json, acc2/pu_*.jsonl, floor json> <plans136_p2.json> > tables_p2.md
JSD cells: per-trace means; contrasts paired over traces. Accuracy paired over items (mean over seeds)."""
import json, glob, sys, collections, os
import numpy as np
R, PJ = sys.argv[1:3]
WINS = ['w0_2K', 'w2_4K', 'w4_8K', 'w8_16K', 'last512', 'all']
P = json.load(open(PJ)); TAGS = list(P.keys()); lab = lambda t: t.replace('p088096', '.09')
J = {os.path.basename(f)[:-10]: json.load(open(f)) for f in glob.glob(f'{R}/p2/*_s128.json')}
def paired(a, b):
    x = np.array(a) - np.array(b); return x.mean(), (x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else float('nan'))
out = ['## JSD vs original bf16 Qwen3.5-4B (chunk 128, 40 traces, bf16 KV, x1e-6)\n']
for t in TAGS:
    out.append(f'\n### budget {lab(t)} MB\n\n| arm | bytes | ' + ' | '.join(WINS) + ' | top-1 |\n|---|---|' + '---|' * (len(WINS) + 1))
    for k in 'AGU':
        c = J.get(k + t)
        if c: out.append(f'| {k} | {P[t][k]["bytes"]} | ' + ' | '.join(f'{c["win"][w]["mean"]*1e6:.1f}' for w in WINS) + f' | {c["top1"]:.4f} |')
    for x, y in (('A', 'G'), ('A', 'U')):
        a, b = J.get(x + t), J.get(y + t)
        if a and b: out.append(f'| **{x} − {y}** | | ' + ' | '.join('%+.1f ± %.1f' % tuple(1e6 * v for v in paired(a['win'][w]['per_item'], b['win'][w]['per_item'])) for w in WINS) + ' | |')
def load(pat):
    d = {}
    for f in glob.glob(pat):
        for l in open(f): r = json.loads(l); d[(r['id'], r['k'])] = r
    return d
ACC = {(k, t): load(f'{R}/acc2/pu_{k}{t}_unc_k*.jsonl') for t in TAGS for k in 'AGU'}
def st(a, b):
    it = collections.defaultdict(list)
    for k in set(a) & set(b): it[k[0]].append(a[k]['value'] - b[k]['value'])
    if len(it) < 2: return 'n/a'
    m = np.array([np.mean(v) for v in it.values()]); return f'{100*m.mean():+.1f} ± {100*m.std(ddof=1)/np.sqrt(len(m)):.1f} ({len(m)} items)'
acc = lambda d: f'{100*np.mean([r["value"] for r in d.values()]):.1f} (rows {len(d)}, cap-hit {100*np.mean([r["hit_cap"] for r in d.values()]):.1f} %)' if d else 'n/a'
out.append('\n## accuracy (fresh 120 MATH x seeds 0,1, cap 16,384, bf16 KV, uncapped)\n\n| arm | ' + ' | '.join(lab(t) + ' MB' for t in TAGS) + ' |\n|---|' + '---|' * len(TAGS))
for k in 'AGU': out.append(f'| {k} | ' + ' | '.join(acc(ACC[(k, t)]) for t in TAGS) + ' |')
out.append('\n| contrast (pt ± paired SE) | ' + ' | '.join(lab(t) + ' MB' for t in TAGS) + ' |\n|---|' + '---|' * len(TAGS))
for x, y in (('A', 'G'), ('A', 'U')): out.append(f'| {x} − {y} | ' + ' | '.join(st(ACC[(x, t)], ACC[(y, t)]) for t in TAGS) + ' |')
print('\n'.join(out))
