"""E-0128 p29 step 4: whole-plan JSD (W16 student, sub40 cost traces) by stride; paired over traces. cwd = p29/jsd dir. usage: python3 ana_p29_s4.py <dir> <out.md>"""
import json, sys, glob, numpy as np
d = sys.argv[1]; R = {}
for f in glob.glob(f'{d}/PLAN_*_s*.json'):
    j = json.load(open(f)); R[(j['tag'], j['stride'])] = j
tags = sorted({k[0] for k in R}); strides = sorted({k[1] for k in R}, reverse=True)
out = []; o = lambda s='': (print(s), out.append(s))
o('Whole-trace mean JSD (x1e-4) vs bf16 teacher, W16 student, W16-generated cost traces (sub40 ids that finished with W16), mean +- SE over traces; last-512 JSD in brackets')
o('| plan | ' + ' | '.join(f'stride {s}' for s in strides) + ' |'); o('|---|' + '---|' * len(strides))
for t in tags:
    row = []
    for s in strides:
        j = R.get((t, s))
        if j is None: row.append('-'); continue
        x = np.array(j['per_item_whole']); l = np.array(j['per_item']); row.append(f'{x.mean()*1e4:.3f}±{x.std(ddof=1)/np.sqrt(len(x))*1e4:.3f} [{l.mean()*1e4:.3f}]')
    o(f'| {t} | ' + ' | '.join(row) + ' |')
o('\nPaired differences (A - B) x1e-6, mean ± SE over traces (negative = A has lower JSD)')
pairs = [('DW82', 'DG82'), ('DW82', 'D82'), ('DG82', 'D82'), ('JW72', 'JG72')]
o('| A - B | ' + ' | '.join(f'stride {s}' for s in strides) + ' |'); o('|---|' + '---|' * len(strides))
for a, b in pairs:
    row = []
    for s in strides:
        if (a, s) in R and (b, s) in R:
            x = np.array(R[(a, s)]['per_item_whole']) - np.array(R[(b, s)]['per_item_whole']); row.append(f'{x.mean()*1e6:+.2f}±{x.std(ddof=1)/np.sqrt(len(x))*1e6:.2f}')
        else: row.append('-')
    o(f'| {a} - {b} | ' + ' | '.join(row) + ' |')
o('\nAccuracy order to match: DG82 >= D82 > DW82 (6-seed acc 79.3 / 77.5 / 73.6); JG72 > JW72 (74.9 / 67.5). A stride "orders like accuracy" if JSD(DG82) <= JSD(D82) < JSD(DW82) and JSD(JG72) < JSD(JW72).')
open(sys.argv[2], 'w').write('\n'.join(out))
