"""mkspecs187ex.py: exact-state (EE) arm on the 634 fresh stage-2 items. Rows = the frozen s2 / s2f rows (same prompt, seed, cap) with
actions = the E-0185 dev-verdict EE action (stopq on all GDN layers); only the 88 fresh MATH of s2_00/01 and all s2f rows. + exsmoke (2 rows, 64 tokens)."""
import json
A = '/data-store1/leesangjun/SSD/SJ/actquant_rloop'
R = [r for r in json.load(open(f"{A}/E-0185/specs/dev_00.json"))['rows']]
act = {json.dumps(r['actions']) for r in R if r['meta'].get('arm') == 'EE'}; assert len(act) == 1, act; act = json.loads(act.pop())
sched = {json.dumps(r['sched']) for r in R if r['meta'].get('arm') == 'EE'}; assert sched == {'[]'}, sched
def rows(t): return json.load(open(f'{A}/E-0187/specs/{t}.json'))['rows']
def ex(r): return dict(r, actions=act, rid=r['rid'] + '_EE', group=r['rid'], meta=dict(r['meta'], arm='EE'))
sets = {f'ex_0{i}': [ex(r) for r in rows(f's2f_0{i}')] for i in range(7)}
sets['ex_07'] = [ex(r) for t in ('s2_00', 's2_01') for r in rows(t) if r['meta'].get('label') == 'fresh' and r['meta']['task'] == 'math']
assert sum(map(len, sets.values())) == 634 and len({r['rid'] for s in sets.values() for r in s}) == 634
sets['ex_smoke'] = [dict(r, n_end=64) for r in sets['ex_00'][:2]]
for t, s in sets.items(): json.dump(dict(plan='HX1017', rows=s), open(f'{A}/E-0187/specs/{t}.json', 'w')); print(t, len(s))
print('action', act)
