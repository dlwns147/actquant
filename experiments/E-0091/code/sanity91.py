"""E-0091 sanity: the official scorers on known answers (gold text -> 1; wrong -> 0; capped -> 0; html: reference -> F1 1, halves 1 / 1;
first half of the gold rows only -> recall ~0.5, halves 1 / 0; empty -> 0). Writes results/smoke/sanity.json."""
import json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tasks91 as T
its = json.load(open('/SSD/actquant_rloop/E-0091/items/smoke_dense.json')); R = []
def chk(name, got, exp, tol=1e-9):
    R.append(dict(case=name, expected=exp, actual=got, tol=tol, ok=abs(got - exp) <= tol)); print(R[-1])
for x in its:
    t = x['task']
    if t in ('vt', 'mk3'):
        chk(f'{t} gold', T.score(x, ' ' + ' '.join(x['gold']), False)['value'], 1.0); chk(f'{t} wrong', T.score(x, ' XXXX', False)['value'], 0.0)
        chk(f'{t} gold but capped', T.score(x, ' ' + ' '.join(x['gold']), True)['value'], 0.0)
    elif t.startswith('qa'):
        g = x['gold'][0]; other = 'garden' if g != 'garden' else 'kitchen'
        chk(f'{t} gold', T.score(x, f'The answer is in the {g}.', False)['value'], 1.0); chk(f'{t} wrong', T.score(x, f'The answer is in the {other}.', False)['value'], 0.0)
    else:
        g = x['gold'][0]; rows = g.strip().split('\n'); n = len(rows) - 1; h = (n + 1) // 2
        s = T.score(x, '```tsv\n' + g + '\n```', False); chk(f'{t} reference f1', s['value'], 1.0); chk(f'{t} reference second half', s['halves']['second'], 1.0)
        s = T.score(x, '```tsv\n' + '\n'.join(rows[:1 + h]) + '\n```', False)
        chk(f'{t} first-half rows: recall', s['recall'], h / n); chk(f'{t} first-half rows: first half', s['halves']['first'], 1.0); chk(f'{t} first-half rows: second half', s['halves']['second'], 0.0)
        chk(f'{t} empty', T.score(x, '', False)['value'], 0.0)
json.dump(R, open('/SSD/actquant_rloop/work/rloop/experiments/E-0091/results/smoke/sanity.json', 'w'), indent=1)
print('ALL OK' if all(r['ok'] for r in R) else 'FAIL', sum(r['ok'] for r in R), '/', len(R))
