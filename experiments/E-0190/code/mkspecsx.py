"""mkspecsx.py PLAN...: specs/x_PLAN.json = EX + RSR rows of the long forced texts (f_HX.json, f_EX.json), header plan = PLAN. repo root"""
import sys, json
A = '/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0190/specs/'; F = [r for s in ('HX', 'EX') for r in json.load(open(A + f'f_{s}.json'))['rows'] if r['meta']['arm'] in ('EX', 'RSR')]; assert len(F) == 36, len(F)
for p in sys.argv[1:]: json.dump(dict(plan=p, rows=F), open(A + f'x_{p}.json', 'w'))
print(len(sys.argv) - 1, {json.dumps(r['sched']) for r in F})
