"""mkspecs190s1.py: E-0190 stage 1 specs, made from the specs of E-0187 step 6b (specs/s6_00..19.json), so prompts, HX text, boundaries, seeds and row names are the same objects.
80 items x 3 seeds x RSR / FLIP (same rows as HX / ST there: codec state up to the boundary, then the rule), 8,192 new tokens. Batches of at most 48 rows (E93_MF = 48 as in step 6b, since the
engine's arithmetic depends on the batch shape): s1_00 = the 4 items of s6_00 (24 rows), s1_01 .. s1_09 = 8 items each (48), s1_10 = the 4 items of s6_19 (24). s1_00 and s1_10 also carry one HX row each,
in the slot it had in step 6b (same prefix, seed, batch shape and slab length): the check that the stored HX rows reproduce. s1_smoke = 2 items, seed 0, HX / RSR / FLIP, 64 new tokens.
BDR (control, driver br190b.py): s1_b00 .. s1_b04 = 16 items x 3 seeds each (48 rows); s1_bsmoke = 2 items, HX / BDR. A spec file that exists is never changed: a different content is an error.
usage (repository root): python3 experiments/E-0190/code/mkspecs190s1.py [OUT_DIR]"""
import json, os, sys
A = '/data-store1/leesangjun/SSD/SJ/actquant_rloop/'; O = sys.argv[1] if len(sys.argv) > 1 else A + 'E-0190/specs'; os.makedirs(O, exist_ok=True); ACT = dict(RSR='rsr', FLIP='rsrflip'); ALL = dict(ACT, BDR='bdr')
S6 = [json.load(open(A + f'E-0187/specs/s6_{b:02d}.json'))['rows'] for b in range(20)]; HX = {(r['group'], r['meta']['s']): r for b in S6 for r in b if r['meta']['arm'] == 'HX'}; IT = [list(dict.fromkeys(r['group'] for r in b)) for b in S6]
assert len(HX) == 240 and len({i for b in IT for i in b}) == 80 and all(r['n_end'] == r['t_b'] + 8192 and r['sched'] == [] for r in HX.values())
def row(k, s, arm, H=8192):
    r = HX[k, s]; r = dict(r, klref=None, n_end=r['t_b'] + H, meta=dict(r['meta'], arm=arm)); return r if arm == 'HX' else dict(r, rid=f'{k}_{arm}_s{s}', sched=[[r['t_b'], [ALL[arm]]]])
def new(items): return [row(k, s, a) for k in items for s in (0, 1, 2) for a in ACT]
def with_hx(rows, b):
    i = next(n for n, r in enumerate(S6[b]) if r['meta']['arm'] == 'HX'); r = S6[b][i]; return rows[:i] + [row(r['group'], r['meta']['s'], 'HX')] + rows[i:]
mid = [k for b in IT[1:19] for k in b]; B = [with_hx(new(IT[0]), 0)] + [new(mid[i:i + 8]) for i in range(0, 72, 8)] + [with_hx(new(IT[19]), 19)]
rid = [r['rid'] for b in B for r in b]; assert len(B) == 11 and len(rid) == len(set(rid)) == 482 and max(map(len, B)) == 48
def put(name, rows):
    t = json.dumps(dict(plan='HX1017', rows=rows)); f = f'{O}/s1_{name}.json'
    if os.path.exists(f): assert open(f).read() == t, f + ' exists with other content'
    else: open(f, 'w').write(t)
for b, rows in enumerate(B): put(f'{b:02d}', rows)
put('smoke', [row(k, 0, a, 64) for k in IT[0][:2] for a in ('HX', *ACT)])
al = [k for b in IT for k in b]; BB = [[row(k, s, 'BDR') for k in al[i:i + 16] for s in (0, 1, 2)] for i in range(0, 80, 16)]; assert len({r['rid'] for b in BB for r in b}) == 240
for b, rows in enumerate(BB): put(f'b{b:02d}', rows)
put('bsmoke', [row(k, 0, a, 64) for k in IT[0][:2] for a in ('HX', 'BDR')])
tm = lambda rows: (max(len(r['prompt_ids']) + r['n_end'] for r in rows) + 16 + 1023) // 1024 * 1024
print('rows per batch', [len(b) for b in B], 'slab length', [tm(b) for b in B], '(step 6b batches 00 and 19:', tm(S6[0]), tm(S6[19]), ')')
print('BDR batches', [len(b) for b in BB], 'slab length', [tm(b) for b in BB], 'steps at most', [max(r['n_end'] for r in b) for b in BB])
