"""mkmix191.py: specs of the h / r swap (E-0191 step 1) from the 200 non-benchmark prompts of E-0190 specs/dRSR_0.json. repo root or any cwd.
A = HX1017 (H), B = DB7 (D). Cells hH_rD (h_src A, r_src B), hD_rH (B, A); seeds k = 0, 1: base + 5e6 + k * 1e6, the same seed in both cells of a prompt.
  m{k}_{g}  k = 0, 1; g = 0..3: 50 prompts (every 4th) x both cells = 100 rows
  self      40 prompts (every 5th) x 2 seeds; BOTH processes load HX1017, h from A and r from B (so the exchange itself is under test, not only the law)
  smoke     4 prompts, 256 tokens, all four cells (pure cells with one source flag) = 16 rows"""
import json, os
A = '/data-store1/leesangjun/SSD/SJ/actquant_rloop/'; O = A + 'E-0191/'; [os.makedirs(O + d, exist_ok=True) for d in ('specs', 'out/mix', 'logs')]
R = json.load(open(A + 'E-0190/specs/dRSR_0.json'))['rows']; assert len(R) == 200 == len({r['group'] for r in R}) == len({r['seed'] for r in R})
CELL = dict(hH_rD='AB', hD_rH='BA', hH_rH='AA', hD_rD='BB'); HD = dict(A='HX1017', B='DB7'); HH = dict(A='HX1017', B='HX1017')
def row(r, c, k, src, cap=16384):
    assert r['hist'] == [] and r['actions'] == [] and r['t_b'] == 1 and r['n_end'] == 16384 and r['sched'] == [[1, ['rsr']]] and r['kind'] == 'Q'
    return dict(rid=f"{r['group']}_{c}_k{k}", group=r['group'], prompt_ids=r['prompt_ids'], hist=[], kind='Q', actions=[], sched=[[1, ['rsr']]], seed=r['seed'] + 5 * 10 ** 6 + k * 10 ** 6, n_end=cap, h_src=src[0], r_src=src[1], meta=dict(r['meta'], arm=c, rep=k))
J = {f'm{k}_{g}': (HD, [row(r, c, k, CELL[c]) for r in R[g::4] for c in ('hH_rD', 'hD_rH')]) for k in (0, 1) for g in range(4)}
J['self'] = (HH, [row(r, 'hH_rH', k, 'AB') for r in R[::5] for k in (0, 1)]); J['smoke'] = (HD, [row(r, c, 0, s, 256) for r in (R[0], R[1], *[r for r in R if r['meta']['kind'] == 'struct'][:2]) for c, s in CELL.items()])
for n, (p, q) in J.items(): assert len({x['rid'] for x in q}) == len(q); json.dump(dict(plans=p, rows=q), open(O + f'specs/{n}.json', 'w')); print(n, p, len(q), 'rows')
