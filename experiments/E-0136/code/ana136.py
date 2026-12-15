"""E-0136 p1 analysis (numpy). usage: ana136.py <results dir with plans/*.json (JSD cells) and acc/pu_*.jsonl> <E-0132 p6 pu dir> > tables.md
JSD: per window mean over traces; A - G paired over traces (SE = sd / sqrt(n)); accuracy: per-item mean over seeds, paired A - G over items."""
import json, glob, sys, collections, os
import numpy as np
R, P6 = sys.argv[1:3]
WINS = ['w0_2K', 'w2_4K', 'w4_8K', 'w8_16K', 'last512', 'all']
J = {os.path.basename(f)[:-10]: json.load(open(f)) for f in glob.glob(f'{R}/plans/*_s128.json')}
def cell(n): return J.get(n.replace('G_', 'G'))
BY = {}
for f in ('plans136_G.json', 'plans136_A2.json'):
    for k, v in json.load(open(f'{R}/plans/{f}')).items(): BY[k.replace('G', 'G_') if k[0] == 'G' else k] = v['bytes']
for k, v in json.load(open(f'{R}/plans/plans118.json')).items(): BY['A1_' + k[1:]] = v['bytes']
def paired(a, b):
    x = np.array(a) - np.array(b); return x.mean(), x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else float('nan')
ARMS = [('A2', 'A2 (measured-cost DP)'), ('A1', 'A1 (E-0118 grad-cost DP)'), ('G', 'G (GGA rule)')]
out = ['## JSD vs original bf16 Qwen3.5-4B (chunk 128, 40 traces, bf16 KV, mean x1e-6; n = traces with that window)\n']
fl = cell('FLOOR'); out.append(f'W4-only floor (fp32 state, no KV quant): ' + ', '.join(f'{w} {fl["win"][w]["mean"]*1e6:.0f} (n={fl["win"][w]["n"]})' for w in WINS) + f'; top-1 {fl["top1"]:.4f}\n')
for B in (9, 20, 30):
    out.append(f'\n### budget {B} MB\n\n| arm | bytes | ' + ' | '.join(WINS) + ' | top-1 |\n|---|---|' + '---|' * (len(WINS) + 1))
    for k, lab in ARMS:
        c = cell(f'{k}_{B}')
        if c: out.append(f'| {lab} | {BY.get(f"{k}_{B}", "")} | ' + ' | '.join(f'{c["win"][w]["mean"]*1e6:.1f}' for w in WINS) + f' | {c["top1"]:.4f} |')
    out.append('\nJSD minus floor (x1e-6), paired over traces, +- SE:\n\n| arm | ' + ' | '.join(WINS) + ' |\n|---|' + '---|' * len(WINS))
    for k, lab in ARMS:
        c = cell(f'{k}_{B}')
        if c: out.append(f'| {lab} | ' + ' | '.join('%+.1f ± %.1f' % tuple(1e6 * v for v in paired(c['win'][w]['per_item'], fl['win'][w]['per_item'])) for w in WINS) + ' |')
    for x, y in (('A2', 'G'), ('A1', 'G'), ('A2', 'A1')):
        a, b = cell(f'{x}_{B}'), cell(f'{y}_{B}')
        if a and b: out.append(f'| **{x} − {y}** | ' + ' | '.join('%+.1f ± %.1f' % tuple(1e6 * v for v in paired(a['win'][w]['per_item'], b['win'][w]['per_item'])) for w in WINS) + ' |')
def load(pat):
    d = {}
    for f in glob.glob(pat):
        for l in open(f): r = json.loads(l); d[(r['id'], r['k'])] = r
    return d
ACC = {k: load(f'{R}/acc/pu_{k}_unc_k*.jsonl') for k in ('A2_9', 'A2_20', 'A2_30', 'A1_9', 'A1_20', 'G9', 'G20', 'G30')}
ACC['A1_30'] = load(f'{P6}/pu_BF16S30_unc_k*.jsonl'); ACC['FLOOR'] = load(f'{P6}/pu_BF16FP_unc_k*.jsonl')
ACC['G_9'] = ACC.pop('G9'); ACC['G_20'] = ACC.pop('G20'); ACC['G_30'] = ACC.pop('G30')
def st(a, b):
    it = collections.defaultdict(list)
    for k in set(a) & set(b): it[k[0]].append(a[k]['value'] - b[k]['value'])
    if len(it) < 2: return 'n/a'
    m = np.array([np.mean(v) for v in it.values()]); return f'{100*m.mean():+.1f} ± {100*m.std(ddof=1)/np.sqrt(len(m)):.1f} ({len(m)} items, {sum(len(v) for v in it.values())} pairs)'
acc = lambda d: f'{100*np.mean([r["value"] for r in d.values()]):.1f} (rows {len(d)}, cap-hit {100*np.mean([r["hit_cap"] for r in d.values()]):.1f} %)' if d else 'n/a'
out.append('\n## accuracy (fresh 120 MATH x seeds 0,1, cap 16,384, bf16 KV, uncapped, no eviction)\n\n| arm | 9 MB | 20 MB | 30 MB |\n|---|---|---|---|')
for k, lab in ARMS: out.append(f'| {lab} | ' + ' | '.join(acc(ACC.get(f'{k}_{B}' if k != 'G' else f'G_{B}', {})) for B in (9, 20, 30)) + ' |')
out.append(f'| floor: fp32 state (E-0132 p6 (a)) | {acc(ACC["FLOOR"])} | | |\n\nA − G (pt ± paired SE over items):\n\n| contrast | 9 MB | 20 MB | 30 MB |\n|---|---|---|---|')
for x, y in (('A2', 'G'), ('A1', 'G'), ('A2', 'A1')):
    g = lambda k, B: ACC.get(f'{k}_{B}' if k != 'G' else f'G_{B}', {})
    out.append(f'| {x} − {y} | ' + ' | '.join(st(g(x, B), g(y, B)) for B in (9, 20, 30)) + ' |')
out.append('| floor − G | ' + ' | '.join(st(ACC['FLOOR'], ACC.get(f'G_{B}', {})) for B in (9, 20, 30)) + ' |')
print('\n'.join(out))
