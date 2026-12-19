"""E-0173 p1: scoring queue (3 arms x 6 lines = 18): quad / srq / b2 on HX1017 widths; items = E-0169 p4's own blocks (MATH_b0, MATH_b1 of p4/queue, ZebraLogic manifest), same order and seeds as E-0169 p4 (no RULER, user G-99).
usage: python mkqueue173.py <out_dir>   (cluster/gs15 paths /SSD/actquant_rloop/...)"""
import sys, os, hashlib
odir = sys.argv[1]; X = '/SSD/actquant_rloop/E-0173'; Q4 = '/SSD/actquant_rloop/E-0169/p4/queue'; Z = '/SSD/actquant_rloop/E-0169/p3/items_final/ZEBRA_MANIFEST169.json'
PLAN = '/SSD/actquant_rloop/E-0169/p4/PLANS/HX1017.pt'; SERVE = X + '/code/serve170.sh'; OUTD = X + '/p3/score'; ARMS = ['quad', 'srq', 'b2']
L = []
for seed in (162001, 162002):
    for tag, task, items in ((f'math_s{seed}_b0', 'math', Q4 + '/MATH_b0.json'), (f'math_s{seed}_b1', 'math', Q4 + '/MATH_b1.json'), (f'zebra_s{seed}', 'zebra', Z)):
        for a in ARMS: L.append(f'{a}_{tag} {PLAN} {task} {seed} {items} {OUTD} 16384 {X}/code/env170_{a}.sh {SERVE}')
assert len(L) == 18
os.makedirs(odir, exist_ok=True); open(f'{odir}/queue_score173.txt', 'w').write('\n'.join(L) + '\n'); print('lines', len(L))
