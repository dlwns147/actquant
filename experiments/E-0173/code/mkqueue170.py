"""E-0170 p1: scoring queue for the two dither arms (quad, iid): 2 arms x 7 lines = 14 lines, in E-0169's line format and block layout. Prepared only, nothing launched.
usage: python mkqueue170.py <plan_DB7.pt> <items_dir> <out_dir>      items_dir = E-0169 p3 items_final (manifests unchanged, not regenerated)
Blocks: MATH 930 = 2 x 465 (sorted by bin and id, alternating: the same blocks as E-0169 mkqueue169.py), Zebra 546, RULER 600 (greedy, seed 162001).
Line: TAG PLANFILE TASK SEED ITEMS OUTDIR CAP ENVFILE SERVEFILE.  Order: seed 162001 MATH b0, b1, Zebra; seed 162002 MATH b0, b1, Zebra; then RULER (arms alternate inside each round)."""
import json, sys, os, hashlib
plan, idir, odir = sys.argv[1:4]; X = '/SSD/actquant_rloop/E-0173'
ARMS = {'quad': X + '/code/env170_quad.sh', 'iid': X + '/code/env170_iid.sh'}; SERVE = X + '/code/serve170.sh'
M = json.load(open(f'{idir}/MATH_MANIFEST169.json')); assert len(M) == 930
BIN = {'2-4K': 0, '4-8K': 1, '8-12K': 2, '12-16K': 3}
M.sort(key=lambda x: (BIN[x['bin']], x['id'])); b0, b1 = M[0::2], M[1::2]; assert len(b0) == len(b1) == 465
os.makedirs(odir, exist_ok=True)
for n, b in (('MATH_b0', b0), ('MATH_b1', b1)): json.dump(b, open(f'{odir}/{n}.json', 'w'))
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
it = lambda n: f'{odir}/{n}.json'; Z = f'{idir}/ZEBRA_MANIFEST169.json'; R = f'{idir}/RULER_MANIFEST169.json'; OUTD = f'{X}/p3/score'; L = []
def line(a, task, seed, items, tag): return f"{a}_{tag} {plan} {task} {seed} {items} {OUTD} 16384 {ARMS[a]} {SERVE}"
for seed in (162001, 162002):
    for tag, task, items in ((f'math_s{seed}_b0', 'math', it('MATH_b0')), (f'math_s{seed}_b1', 'math', it('MATH_b1')), (f'zebra_s{seed}', 'zebra', Z)):
        for a in ARMS: L.append(line(a, task, seed, items, tag))
for a in ARMS: L.append(line(a, 'ruler', 162001, R, 'ruler'))
assert len(L) == 14
open(f'{odir}/queue_score170.txt', 'w').write('\n'.join(L) + '\n')
print('lines', len(L), json.dumps(dict(math_b0=sha(it('MATH_b0')), math_b1=sha(it('MATH_b1')), zebra=sha(Z), ruler=sha(R), queue=sha(f'{odir}/queue_score170.txt'))))
