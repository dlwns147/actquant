"""E-0175 p1: scoring queue for the two published arms (weyl = DM 5, sr = DM 6) at HX1017: 2 arms x 6 lines = 12 lines, E-0173's line format, items and blocks (E-0169 p4 MATH_b0 / MATH_b1, E-0169 p3 ZebraLogic manifest).
Order: seed 162001 MATH b0, b1, Zebra; seed 162002 MATH b0, b1, Zebra (arms alternate inside each round).  No RULER (user G-99).   usage: python mkqueue175.py <out_queue_file>"""
import sys
X = '/SSD/actquant_rloop/E-0175'; PLAN = '/SSD/actquant_rloop/E-0169/p4/PLANS/HX1017.pt'; OUTD = X + '/p3/score'
ARMS = {'weyl': X + '/code/env170_weyl.sh', 'sr': X + '/code/env170_sr.sh'}; SERVE = X + '/code/serve170.sh'
B = '/SSD/actquant_rloop/E-0169/p4/queue'; Z = '/SSD/actquant_rloop/E-0169/p3/items_final/ZEBRA_MANIFEST169.json'; L = []
for seed in (162001, 162002):
    for tag, task, items in ((f'math_s{seed}_b0', 'math', f'{B}/MATH_b0.json'), (f'math_s{seed}_b1', 'math', f'{B}/MATH_b1.json'), (f'zebra_s{seed}', 'zebra', Z)):
        for a in ARMS: L.append(f"{a}_{tag} {PLAN} {task} {seed} {items} {OUTD} 16384 {ARMS[a]} {SERVE}")
assert len(L) == 12; open(sys.argv[1], 'w').write('\n'.join(L) + '\n'); print('lines', len(L))
