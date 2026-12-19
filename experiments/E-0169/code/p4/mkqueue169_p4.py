"""E-0169 p4: block manifests + verdict queue for the distinct plans (7 columns: TAG PLAN TASK SEED ITEMS OUTDIR CAP). Same blocks as p3 mkqueue169.py (MATH 2 x 465 sorted by bin, id and alternating; Zebra 546; RULER 600).
Rounds so the arms stay equally complete: seed 162001 MATH b0, b1, Zebra; seed 162002 MATH b0, b1, Zebra; then RULER (greedy, seed 162001).
usage: python mkqueue169_p4.py <items_dir> <out_dir>"""
import json, sys, os, hashlib
P = '/SSD/actquant_rloop/E-0169/p4'; PL = ['G7', 'DB7', 'SHAM', 'RS', 'HX1017']
idir, odir = sys.argv[1:3]
M = json.load(open(f'{idir}/MATH_MANIFEST169.json')); assert len(M) == 930
BIN = {'2-4K': 0, '4-8K': 1, '8-12K': 2, '12-16K': 3}; M.sort(key=lambda x: (BIN[x['bin']], x['id'])); b0, b1 = M[0::2], M[1::2]; assert len(b0) == len(b1) == 465
os.makedirs(odir, exist_ok=True)
for n, b in (('MATH_b0', b0), ('MATH_b1', b1)): json.dump(b, open(f'{odir}/{n}.json', 'w'))
it = lambda n: f'{odir}/{n}.json'; Z = f'{idir}/ZEBRA_MANIFEST169.json'; R = f'{idir}/RULER_MANIFEST169.json'; L = []
for seed in (162001, 162002):
    for tag, task, items in ((f'math_s{seed}_b0', 'math', it('MATH_b0')), (f'math_s{seed}_b1', 'math', it('MATH_b1')), (f'zebra_s{seed}', 'zebra', Z)):
        for a in PL: L.append(f'{a}_{tag} {P}/PLANS/{a}.pt {task} {seed} {items} {P}/score 16384')
for a in PL: L.append(f'{a}_ruler {P}/PLANS/{a}.pt ruler 162001 {R} {P}/score 16384')
open(f'{odir}/queue_score169.txt', 'w').write('\n'.join(L) + '\n'); sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()[:16]
print('lines', len(L), 'MATH', sha(it('MATH_b0')), sha(it('MATH_b1')), 'zebra', sha(Z), 'ruler', sha(R))
