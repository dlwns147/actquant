"""E-0169 p3: block manifests + scoring queue for the eight arms (prepare only; nothing is scored here).
usage: python mkqueue169.py <arms.json> <items_dir> <out_dir> [X]
arms.json: {"G7": {"plan": path, "env": optional env file, "serve": optional serve script}, "DB7": ..., "SHAM", "RS", "A1", "A1c", "B1", "B1c"}   (p1 / p2 fill plan and engine lines)
items_dir holds MATH_MANIFEST169.json, ZEBRA_MANIFEST169.json, RULER_MANIFEST169.json. Writes <out_dir>/{MATH_b0,MATH_b1}.json (465 each; sorted by bin and id, alternating, so each block
keeps the bin mix), <out_dir>/queue_score169.txt (one line per (arm, task, seed, block), ordered by rounds so that at every moment the eight arms are equally complete).
Line: TAG PLANFILE TASK SEED ITEMS OUTDIR CAP ENVFILE SERVEFILE   (queue_score169.sh reads the two extra columns; '-' = the E-0168 defaults)
Blocks: MATH 930 = 2 x 465, Zebra 546 = 1 block, RULER 600 = 1 block (>= 450 rows each except none; RULER greedy, seed 162001)."""
import json, sys, os, hashlib
ARMS = ['G7', 'DB7', 'SHAM', 'RS', 'A1', 'A1c', 'B1', 'B1c']
arms_f, idir, odir = sys.argv[1:4]; X = sys.argv[4] if len(sys.argv) > 4 else '/SSD/actquant_rloop/E-0169/p3'
A = json.load(open(arms_f)); assert all(a in A for a in ARMS), [a for a in ARMS if a not in A]
M = json.load(open(f'{idir}/MATH_MANIFEST169.json')); assert len(M) == 930
BIN = {'2-4K': 0, '4-8K': 1, '8-12K': 2, '12-16K': 3}
M.sort(key=lambda x: (BIN[x['bin']], x['id'])); b0, b1 = M[0::2], M[1::2]; assert len(b0) == len(b1) == 465
os.makedirs(odir, exist_ok=True)
for n, b in (('MATH_b0', b0), ('MATH_b1', b1)): json.dump(b, open(f'{odir}/{n}.json', 'w'))
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()[:16]
it = lambda n: f'{odir}/{n}.json'
Z = f'{idir}/ZEBRA_MANIFEST169.json'; R = f'{idir}/RULER_MANIFEST169.json'; OUTD = f'{X}/score'
L = []
def line(a, task, seed, items, tag):
    d = A[a]; return f"{a}_{tag} {d['plan']} {task} {seed} {items} {OUTD} 16384 {d.get('env', '-')} {d.get('serve', '-')}"
for seed in (162001, 162002):                                 # rounds: seed 162001 MATH b0, b1, Zebra; seed 162002 MATH b0, b1, Zebra; then RULER
    for tag, task, items in ((f'math_s{seed}_b0', 'math', it('MATH_b0')), (f'math_s{seed}_b1', 'math', it('MATH_b1')), (f'zebra_s{seed}', 'zebra', Z)):
        for a in ARMS: L.append(line(a, task, seed, items, tag))
for a in ARMS: L.append(line(a, 'ruler', 162001, R, 'ruler'))
open(f'{odir}/queue_score169.txt', 'w').write('\n'.join(L) + '\n')
print('lines', len(L), 'MATH block sha', sha(it('MATH_b0')), sha(it('MATH_b1')), 'zebra', sha(Z), 'ruler', sha(R))
