"""E-0162 p1 steps 1-3: classify every MATH strata item and every ZebraLogic puzzle by what it was used for.
Input: results/data/src162.json (per id: exp|kind|file), strata118.json, pool120.json, screen120.json, zebra parquet, zacc162.json. CPU only.
usage: python class162.py <indir> <outdir>"""
import json, sys, collections, re, pyarrow.parquet as pq
I, O = sys.argv[1], sys.argv[2]
src = json.load(open(f'{O}/src162.json'))
st = json.load(open(f'{I}/E-0118/items/strata118.json'))['items']; ST = {x['id']: x for x in st}
pool = {x['id']: x for x in json.load(open(f'{I}/E-0120/items/pool120.json'))}
scr = {x['id'] for x in json.load(open(f'{I}/E-0120/items/screen120.json'))}
tab = {'zebra|' + r['id']: r for r in pq.read_table(f'{I}/E-0111/data/zebra_grid_test.parquet').to_pylist()}
# role of an experiment (one line of evidence each, from experiments/E-xxxx/report.md and the arm names stored in the rows)
CHOOSE_STRICT = {'E-0118', 'E-0121', 'E-0124', 'E-0125', 'E-0126', 'E-0128'}        # pilot118 + plan / KV / engine search; E-0128 p52-p73 DB7, HX1017
CHOOSE_BROAD = CHOOSE_STRICT | {'E-0132', 'E-0097', 'E-0113', 'E-0115', 'E-0116', 'E-0117', 'E-0120'}   # E-0132 acc52: P52DB7 / P73HX1017 / P7x plan cells on 240 items
SCORED = {'E-0130', 'E-0134', 'E-0135', 'E-0136', 'E-0137', 'E-0138', 'E-0142', 'E-0156', 'E-0160', 'E-0111', 'E-0133'}
def facts(i):
    f = collections.defaultdict(set)
    for s in src.get(i, []):
        e, k, a = s.split('|'); f[e].add(k)
    return f
def cls(i):
    f = facts(i); kinds = {k for e in f for k in f[e]}
    if i.startswith('zebra|'):   # no ZebraLogic item entered a plan choice: the zebra rows are DP-vs-rule / K3-state comparisons (E-0128 p18, E-0132 p5, E-0136, E-0111 LSP, E-0156, E-0160)
        if any(k == 'row' for e in f for k in f[e]): return 'scored_only'
        if any((e == 'E-0106') or (e == 'E-0111' and k == 'scan') for e in f for k in f[e]): return 'length_screen_only'   # E-0132 report line 66: A0 screen only
        if kinds: return 'listed_only'
        return 'never'
    cs = any(e in CHOOSE_STRICT and (k != 'screen118') for e in f for k in f[e])
    cb = any(e in CHOOSE_BROAD and (k != 'screen118') for e in f for k in f[e])
    sc = any(e in SCORED and k == 'row' for e in f for k in f[e]) or any(e == 'E-0132' and k == 'a0ref' for e in f for k in f[e]) or any(e in CHOOSE_BROAD and k == 'a0ref' for e in f for k in f[e])
    lst = any(k in ('set', 'other', 'scan') for e in f for k in f[e])
    if cs: return 'choose_strict'
    if cb: return 'choose_broad_only'
    if sc: return 'scored_only'
    if lst: return 'listed_only'
    if 'screen118' in kinds: return 'length_screen_only'
    return 'never'
out = {}; R = []
# ---- MATH
mc = collections.Counter(); bybin = collections.defaultdict(collections.Counter); rows = []
for i, x in ST.items():
    c = cls(i); mc[c] += 1; bybin[x['bin']][c] += 1
    rows.append(dict(id=i, bin=x['bin'], a0_len=x['a0_len'], level=x['level'], subject=x['subject'], cls=c, exps=sorted({s.rsplit('|', 2)[0] + ':' + s.split('|')[1] for s in src.get(i, [])})))
out['math_strata'] = dict(n=len(ST), classes=dict(mc), by_bin={b: dict(v) for b, v in sorted(bybin.items())})
# universe accounting
allm = [i for i in src if i.startswith('mathtrain')]
screened = set(json.load(open(f'{I}/E-0118/items/strata118.json'))['info'].get('pilot_ids', []))
scr_rows = {i for i in src if any(s.startswith('E-0118|screen118') for s in src[i])}
out['math_universe'] = dict(pool120=len(pool), screen120_excluded=len(scr), screened_by_E0118=len(scr_rows), strata=len(ST), screened_not_strata=len(scr_rows - set(ST)),
                            pool_not_screened=len(set(pool) - scr_rows - scr), ids_found_total=len(allm), found_in_strata=len(set(allm) & set(ST)), found_in_pool_not_strata=len((set(allm) & set(pool)) - set(ST)), found_outside_pool=len(set(allm) - set(pool)))
# the audit159 arithmetic: used = scored(non-E0118,non-a0ref) | sets | scan | other, all universes
U = set()
for i, v in src.items():
    for s in v:
        e, k, a = s.split('|')
        if k in ('set', 'other', 'scan') or (k == 'row' and e != 'E-0118'): U.add(i)
out['audit159_arithmetic'] = dict(used_all_universes=len(U), used_math_in_strata=len(U & set(ST)), used_math_outside_strata=len({i for i in U if i.startswith('mathtrain')} - set(ST)), used_zebra=len({i for i in U if i.startswith('zebra')}),
                                  strata_not_in_U=len(set(ST) - U), strata_in_U_via_E0118_rows=len({i for i in ST if i in U} ), e0118_nonscreen_rows_in_strata=len({i for i in ST if any(s.startswith('E-0118|row') for s in src.get(i, []))}))
# ---- Zebra
Z = {}; zc = collections.defaultdict(collections.Counter); zrows = []
for i, r in tab.items():
    c = cls(i); g = r['size']; zc[g][c] += 1
    zrows.append(dict(id=i, grid=g, cls=c, exps=sorted({s.rsplit('|', 2)[0] + ':' + s.split('|')[1] for s in src.get(i, [])})))
out['zebra'] = dict(n=len(tab), by_grid={g: dict(v) for g, v in sorted(zc.items(), key=lambda t: tuple(int(q) for q in t[0].split('*')))}, totals=dict(sum((Counter_ for Counter_ in zc.values()), collections.Counter())))
json.dump(dict(math=rows, zebra=zrows), open(f'{O}/class162_items.json', 'w'))
json.dump(out, open(f'{O}/class162_summary.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
