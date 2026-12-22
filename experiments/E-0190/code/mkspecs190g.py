"""E-0189 plans on the 18 long forced texts: rows EX (exact from token 1) + ARM, from specs f_HX / f_EX. usage (repo root)"""
import json
A = '/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0190/specs/'; F = [r for s in ('HX', 'EX') for r in json.load(open(A + f'f_{s}.json'))['rows'] if r['meta']['arm'] in ('EX', 'HX')]; assert len(F) == 36
for a in ('n-G7', 'n-G7M3', 'n-F3', 'n-DPM4', 'n-DB7', 'q-G7M3'):
    R = [r if r['meta']['arm'] == 'EX' else dict(r, rid=r['rid'][:-2] + a, meta=dict(r['meta'], arm=a)) for r in F]; json.dump(dict(plan=a[2:], rows=R), open(A + f'g_{a}.json', 'w')); 
    if a == 'n-G7': json.dump(dict(plan=a[2:], rows=[dict(r, hist=r['hist'][:64], n_end=64) for r in R[:4]]), open(A + 'g_smoke.json', 'w'))
print('ok')
