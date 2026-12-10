"""E-0091 rev 5 sanity (CPU only): official scorers on known answers over EVERY cell item of both models -> results/smoke/sanity5.json.
html: reference -> F1 1, halves 1 / 1; first half of the rows -> recall = share of gold rows equal to a first-half row (h/n without duplicates), halves 1 / (0, or the share of second-half rows equal to a first-half row); empty -> 0.
countdown: reference trace + solution -> accuracy 1, partial 1; reference cut at 50% of its characters (no solution) -> accuracy 0, partial in (0, 1);
           a wrong solution -> 0; an unsafe solution text -> 0 with guarded=True (eval never called)."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import score5 as S
R = []; bad = []
def chk(name, ok, detail):
    R.append(dict(case=name, ok=bool(ok), detail=detail))
    if not ok: bad.append(R[-1])
for m in ('dense', 'hybrid'):
    for x in json.load(open(f'/SSD/actquant_rloop/E-0091/items/r5_{m}.json')) + json.load(open(f'/SSD/actquant_rloop/E-0091/items/r5_smoke_{m}.json')):
        g = x['gold'][0]
        if x['task'] == 'html_2k':
            rows = g.strip().split('\n'); n = len(rows) - 1; h = (n + 1) // 2
            s = S.score(x, '```tsv\n' + g + '\n```'); chk(f'{m} {x["id"]} ref', s['value'] == 1 and s['halves']['first'] == 1 and s['halves']['second'] in (1, None), s['value'])
            s = S.score(x, '```tsv\n' + '\n'.join(rows[:1 + h]) + '\n```'); body = rows[1:]; first = set(body[:h]); exp = sum(r in first for r in body) / n          # duplicate rows: a second-half row equal to a first-half row is recalled
            hv = s['halves']; cons = (h * hv['first'] + (n - h) * (hv['second'] or 0)) / n          # official normalisation can merge more duplicates than raw strings
            chk(f'{m} {x["id"]} first half', abs(s['recall'] - cons) < 1e-9 and s['recall'] >= exp - 1e-9 and hv['first'] == 1 and (hv['second'] is None or hv['second'] >= sum(r in first for r in body[h:]) / (n - h) - 1e-9), (s['recall'], exp, s['halves']))
            chk(f'{m} {x["id"]} empty', S.score(x, '')['value'] == 0, 0)
        else:
            s = S.score(x, g); chk(f'{m} {x["id"]} ref', s['value'] == 1 and s['partial'] == 1, s)
            s = S.score(x, g[:len(g) // 2]); chk(f'{m} {x["id"]} cut 50%', s['value'] == 0 and s['partial'] is not None and 0 < s['partial'] < 1, s)
            s = S.score(x, '# Search Procedure\nInitial\n\n<Solution>\n1 + 1 = 2\n2 + 2 = 4\n4 + 4 = 8\n</Solution>'); chk(f'{m} {x["id"]} wrong', s['value'] == 0, s)
            s = S.score(x, "<Solution>\n__import__('os').getcwd() = 1\n1 + 1 = 2\n2 + 2 = 4\n</Solution>"); chk(f'{m} {x["id"]} unsafe', s['value'] == 0 and s['guarded'], s)
out = dict(n_checks=len(R), n_ok=sum(r['ok'] for r in R), failures=bad[:20])
json.dump(out, open('/SSD/actquant_rloop/work/rloop/experiments/E-0091/results/smoke/sanity5.json', 'w'), indent=1)
print(out['n_ok'], '/', out['n_checks'], 'ALL OK' if not bad else 'FAIL', bad[:3])
