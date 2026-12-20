"""E-0183 queue (queue_score170.sh line format: TAG PLAN TASK SEED ITEMS OUT CAP ENVF SERVE). quad codec (E-0180 env170_quad.sh), seed 162001, cap 16384, E-0180 engine copy.
B panel: arms x {math200, zebra546}; C panel: arms x {math200, zebra150}. usage: mkqueue183.py OUTFILE"""
import sys
X = '/SSD/actquant_rloop/E-0183'; E0 = '/SSD/actquant_rloop/E-0180'; PL = X + '/plans'; OUT = X + '/score'; SERVE = E0 + '/code/serve170.sh'; ENV = E0 + '/code/env170_quad.sh'
M = E0 + '/poc/math200.json'; Z150 = E0 + '/poc/zebra150.json'; Z546 = '/SSD/actquant_rloop/E-0169/p3/items_final/ZEBRA_MANIFEST169.json'; seed = 162001
def ln(arm, task, items, tag): return f"{arm}_{tag} {PL}/{arm}.pt {task} {seed} {items} {OUT} 16384 {ENV} {SERVE}"
L = []
for arm in ('HX1017', 'B2T'): L += [ln(arm, 'math', M, 'math200'), ln(arm, 'zebra', Z546, 'zebra546')]
for arm in ('C5q', 'DB7T', 'B2cT'): L += [ln(arm, 'math', M, 'math200'), ln(arm, 'zebra', Z150, 'zebra150')]
L += [ln('HX1017', 'zebra', Z150, 'zebra150')]
for arm in ('H0_5', 'H6_11', 'H12_17', 'H18_23', 'CTRL', 'B2old'): L += [ln(arm, 'math', M, 'math200'), ln(arm, 'zebra', Z546, 'zebra546')]
open(sys.argv[1], 'w').write('\n'.join(L) + '\n'); print(len(L), 'lines')
