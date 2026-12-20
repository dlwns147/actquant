"""E-0180 PoC queue (E-0173 line format, queue_score170.sh): arms weylsd (DM 7), weyl (DM 5, rerun control), quad (DM 1, rerun), nearest (DM 0, rerun) x {math200, zebra150}, seed 162001, cap 16384, HX1017 plan,
all through the same engine copy (E-0180/eng) on the same GPU.  Order: weylsd first.  usage: python mkqueue180.py <out_queue_file> [pre]   ('pre' = 1-item preflight lines, tags pre_*)"""
import sys
X = '/SSD/actquant_rloop/E-0180'; PLAN = '/SSD/actquant_rloop/E-0169/p4/PLANS/HX1017.pt'; PRE = len(sys.argv) > 2 and sys.argv[2] == 'pre'; OUTD = X + ('/p3/pre' if PRE else '/p3/score')
ARMS = ['weylsd', 'weyl', 'quad', 'nearest']; SERVE = X + '/code/serve170.sh'; L = []; seed = 162001
for a in ARMS:
    for task, items in (('math', X + '/poc/math200.json'), ('zebra', X + '/poc/zebra150.json')):
        L.append(f"{'pre_' if PRE else ''}{a}_{task}_s{seed} {PLAN} {task} {seed} {items} {OUTD} 16384 {X}/code/env170_{a}.sh {SERVE}")
open(sys.argv[1], 'w').write('\n'.join(L) + '\n'); print('lines', len(L))
