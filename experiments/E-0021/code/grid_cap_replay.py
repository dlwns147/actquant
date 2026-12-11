"""E-0021 (rloop iter 57, S7): replay the archived Qwen3-8B grid selections and lock hard-cap grid comparators (C-0073).
Prereg: rloop/experiments/E-0021/prereg.md (hash-locked).  CPU only, reads stored artifacts only.  Run from the search dir:
    python3 -B tests/rloop/grid_cap_replay.py --budget 5.155 --out /tmp/x       # one item: one budget, all 520 rows, both rules
    python3 -B tests/rloop/grid_cap_replay.py --out <dir>                        # full: fixtures, 10 historical labels, 12 caps, manifest
Historical rule = the grid branch of tests/analysis/rashomon_select.py (lines 33-37), extracted without running that script:
    box = rows with float(b) <= mem_GiB <= 1.005*float(b), mem_GiB = get_net_info(...)['memory'] / 2**30; pick = first min stored J.
Hard-cap rule: repo_bytes <= floor(Decimal(b) * 2**30); pick = first min stored J (original archive order).
Recount definitions and constants are taken from E-0010's e0010_panel_memory.py by AST extraction (no top-level code of it runs)."""
import os, sys, json, csv, math, ast, hashlib, argparse, collections, types, subprocess
from decimal import Decimal
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, os.getcwd())
from utils.func import get_net_info, layer_tokens, THINK_RESIDUAL

M = 'Qwen3-8B'; T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'
STATS = f'save/awq_table/rescored/{M}_seed_grid512_gjsdlogkeep_reg/iter_0.stats'
S0CSV = f'save/awq_table/2611030000_{M}_{T}_p2sel_moo4_keep/archs.csv'
GRIDCSV = f'save/awq_table/2611230600_{M}_{T}_grid/archs.csv'
PICKER = 'tests/analysis/rashomon_select.py'
E10 = '/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0010/code/e0010_panel_memory.py'
SOURCES = [STATS, S0CSV, GRIDCSV, PICKER, 'config/qwen3.json', 'utils/__init__.py', 'utils/func.py', E10, os.path.abspath(__file__)]
CHARTER_CAPS = ['4.548', '4.750', '4.953', '5.155', '5.357', '5.560', '5.762', '5.964', '6.166', '6.368']
PRIMARY = ['5.155', '5.762']
CONVS = {'recount_rotary_cache': ('code', 'dense'), 'recount_inv_freq_only': ('deployed', 'dense'), 'recount_kivi_word': ('deployed', 'kivi')}

def sha(p): return hashlib.sha256(open(p, 'rb').read()).hexdigest()
def akey(a): return json.dumps(a, sort_keys=True)
def ahash(a): return hashlib.sha256(akey(a).encode()).hexdigest()
def cap_bytes(b): return int(math.floor(Decimal(b) * 2 ** 30))

# ------------------------------------------------------------- selection rules (one code path for fixtures and real rows)
def hist_filter(mem_bytes, bf):           # verbatim semantics of rashomon_select.py line 33 (mem in GiB float)
    g = mem_bytes / 2 ** 30; return bf <= g <= 1.005 * bf
def first_min(rows):                       # python min() returns the first minimum, as in rashomon_select.py line 35
    return min(rows, key=lambda x: x['J']) if rows else None
def select(rows, b, rule, bf=None, cap=None):
    if rule == 'historical':
        bf = float(b) if bf is None else bf; elig = [x for x in rows if hist_filter(x['repo_bytes'], bf)]
    else:
        cap = cap_bytes(b) if cap is None else cap; elig = [x for x in rows if x['repo_bytes'] <= cap]
    return elig, first_min(elig)

# ------------------------------------------------------------- recount definitions reused from E-0010 (AST extraction)
def load_e10():
    tree = ast.parse(open(E10).read()); want = {'packed_bytes', 'kivi_packed_bytes', 'group_meta_bytes', 'mask_bytes', 'recount'}
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in want]
    consts = [n for n in tree.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Tuple) and [getattr(e, 'id', '') for e in t.elts] == ['NT', 'RES_L', 'SINK', 'GS'] for t in n.targets)]
    assert {n.name for n in nodes} == want and len(consts) == 1, 'E-0010 definitions not found'
    ns = dict(math=math, collections=collections, layer_tokens=layer_tokens, THINK_RESIDUAL=THINK_RESIDUAL,
              cfg=json.load(open('config/qwen3.json'))[M])
    exec(compile(ast.Module(body=consts + nodes, type_ignores=[]), E10, 'exec'), ns)
    assert (ns['NT'], ns['RES_L'], ns['SINK'], ns['GS']) == (16384, 128, 8, {'w': 128, 'k': 128, 'v': 128}), 'E-0010 constants differ from prereg'
    return ns

def fixtures(E):
    F = {}
    mk = lambda specs: [dict(row=i, repo_bytes=c, J=float(s), a={'id': i}) for i, (c, s) in enumerate(specs)]
    rows = mk([(9999, 2), (10000, 3), (10001, 1), (10051, 0)]); bf = 10000 / 2 ** 30
    _, h = select(rows, None, 'historical', bf=bf); _, c = select(rows, None, 'hard_cap', cap=10000)
    F['known_answer'] = dict(hist_pick_bytes=h['repo_bytes'], hard_pick_bytes=c['repo_bytes'], ok=h['repo_bytes'] == 10001 and c['repo_bytes'] == 9999)
    rows = mk([(9000, 1), (9500, 1), (9800, 5)]); _, c = select(rows, None, 'hard_cap', cap=10000)
    F['score_tie_first_wins'] = dict(pick_row=c['row'], ok=c['row'] == 0)
    rows = mk([(9000, 2), (10000, 1), (10001, 0)]); _, c = select(rows, None, 'hard_cap', cap=10000)
    F['exact_cap_winner'] = dict(pick_bytes=c['repo_bytes'], ok=c['repo_bytes'] == 10000)
    rows = mk([(10001, 1), (12000, 0)]); el, c = select(rows, None, 'hard_cap', cap=10000)
    F['empty_feasible_set'] = dict(eligible=len(el), pick=c, min_cost=min(x['repo_bytes'] for x in rows), ok=c is None and not el)
    F['cap_bytes_decimal'] = dict(b='5.155', got=cap_bytes('5.155'), hand=5535139102, ok=cap_bytes("5.155") == 5535139102)  # 5.155*2^30 = 5535139102.72
    F['e10_packed_bytes'] = dict(ok=E['packed_bytes'](7, 4) == 4 and E['kivi_packed_bytes'](11, 3) == 8 and E['group_meta_bytes'](200, 128) == 8)
    F['all_ok'] = all(v['ok'] for v in F.values())
    return F

def provenance():
    P = {'source_sha256': {p: sha(p) for p in SOURCES}}
    try:
        P['git_head'] = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True, timeout=20).stdout.strip()
        P['picker_git_log'] = subprocess.run(['git', 'log', '-3', '--format=%H %ci %s', '--', PICKER], capture_output=True, text=True, timeout=20).stdout.strip()
        P['picker_git_status'] = subprocess.run(['git', 'status', '--porcelain', '--', PICKER, 'utils/func.py', 'config/qwen3.json'], capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception as e: P['git_error'] = repr(e)
    P['mtime'] = {p: os.path.getmtime(p) for p in SOURCES}
    return P

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--budget'); ap.add_argument('--out', required=True); A = ap.parse_args()
    os.makedirs(A.out, exist_ok=True); E = load_e10(); cfg = E['cfg']
    FX = fixtures(E); print('fixtures', json.dumps(FX), flush=True)
    if not FX['all_ok']: json.dump(dict(fixtures=FX, aborted=True), open(f'{A.out}/grid_cap_manifest.json', 'w'), indent=1); sys.exit(2)
    # ---- input integrity
    G = json.load(open(STATS))['archive']; csv.field_size_limit(10 ** 9)
    S0 = list(csv.DictReader(open(S0CSV)))[:10]; GR = list(csv.DictReader(open(GRIDCSV)))
    labels = [r['budget'] for r in S0]
    INT = dict(n_rows=len(G), scores_finite=all(math.isfinite(float(e[1])) for e in G), n_labels=len(labels), labels=labels,
               grid_labels=[r['budget'] for r in GR], labels_equal=labels == [r['budget'] for r in GR])
    INT['ok'] = INT['n_rows'] == 520 and INT['scores_finite'] and INT['labels_equal'] and len(labels) == 10
    rows = []
    for i, e in enumerate(G):
        rb = get_net_info(e[0], cfg, {'w': 128, 'k': 128, 'v': 128}, n_token=16384, residual_length=128, attn_sink=8)['memory']
        rows.append(dict(row=i, a=e[0], J=float(e[1]), repo_bytes=rb, key=akey(e[0])))
    INT['repo_bytes_fractional_rows'] = [x['row'] for x in rows if not float(x['repo_bytes']).is_integer()]
    INT['unique_archs'] = len({x['key'] for x in rows}); print('integrity', json.dumps({k: v for k, v in INT.items() if k != 'labels'}), flush=True)
    RC = {}
    def recounts(x):
        if x['row'] not in RC: RC[x['row']] = {n: E['recount'](x['a'], c, p)[0] for n, (c, p) in CONVS.items()}
        return RC[x['row']]
    bykey = collections.defaultdict(list)
    for x in rows: bykey[x['key']].append(x['row'])
    ARCH = {r['budget']: r for r in GR}

    def record(b, rule):
        cb = cap_bytes(b); elig, p = select(rows, b, rule)
        ar = ARCH.get(b); rec = dict(budget_string=b, cap_bytes=cb, rule=rule, eligible_count=len(elig),
                                     eligible_unique_archs=len({x['key'] for x in elig}), row_count=len(rows))
        if rule == 'historical': rec['box_bytes_float'] = [float(b) * 2 ** 30, 1.005 * float(b) * 2 ** 30]
        if p is None:
            mc = min(rows, key=lambda x: (x['repo_bytes'], x['row']))
            rec.update(source_row=None, arch_sha256=None, stored_J=None, repo_bytes=None, recount_bytes_by_convention=None, slack_bytes=None,
                       min_grid_cost_bytes=mc['repo_bytes'], min_grid_cost_row=mc['row'], byte_shortfall=mc['repo_bytes'] - cb)
        else:
            rcs = recounts(p)
            rec.update(source_row=p['row'], arch_sha256=ahash(p['a']), stored_J=p['J'], repo_bytes=p['repo_bytes'],
                       repo_bytes_fractional=not float(p['repo_bytes']).is_integer(), recount_bytes_by_convention=rcs,
                       slack_bytes=cb - p['repo_bytes'], slack_by_convention={k: cb - v for k, v in rcs.items()},
                       feasible_hard_cap=p['repo_bytes'] <= cb, feasible_by_convention={k: v <= cb for k, v in rcs.items()},
                       rows_with_same_arch=bykey[p['key']], arch=p['a'])
            rec['recount_crosses_cap'] = any(v != rec['feasible_hard_cap'] for v in rec['feasible_by_convention'].values())
        if ar is None:
            rec.update(arch_matches_archive=None, score_matches_archive=None, band_count_matches_archive=None, archive_present=False)
        else:
            aa = json.loads(ar['arch_json']); ak = akey(aa); ajr = [x for x in rows if x['key'] == ak]
            rec.update(archive_present=True, archive_arch_sha256=ahash(aa), archive_J=float(ar['j']), archive_band=int(ar['band']),
                       arch_matches_archive=(p is not None and p['key'] == ak),
                       score_matches_archive=(p is not None and p['J'] == float(ar['j'])),
                       band_count_matches_archive=(len(elig) == int(ar['band'])) if rule == 'historical' else None,
                       archive_rows=[x['row'] for x in ajr])
            if ajr:
                x0 = ajr[0]; rcs = recounts(x0)
                rec['archive_arch'] = dict(row=x0['row'], stored_J=x0['J'], repo_bytes=x0['repo_bytes'], slack_bytes=cb - x0['repo_bytes'],
                                           feasible_hard_cap=x0['repo_bytes'] <= cb, recount_bytes_by_convention=rcs,
                                           feasible_by_convention={k: v <= cb for k, v in rcs.items()},
                                           repo_GiB=x0['repo_bytes'] / 2 ** 30)
        return rec

    if A.budget:
        recs = [record(A.budget, 'historical'), record(A.budget, 'hard_cap')]
        json.dump(dict(fixtures=FX, integrity=INT, records=recs), open(f'{A.out}/one_item.json', 'w'), indent=1)
        for r in recs: print(json.dumps({k: v for k, v in r.items() if k not in ('arch', 'box_bytes_float')}), flush=True)
        return
    HIST = [record(b, 'historical') for b in labels]
    caps = CHARTER_CAPS + [b for b in labels if b not in CHARTER_CAPS]
    HARD = [record(b, 'hard_cap') for b in caps]
    # ---- verification pass: every pick re-derived from the source rows
    VER = []
    for r in HIST + HARD:
        if r['source_row'] is None: continue
        x = rows[r['source_row']]
        VER.append(ahash(x['a']) == r['arch_sha256'] and x['J'] == r['stored_J'] and x['repo_bytes'] == r['repo_bytes']
                   and (r['rule'] != 'hard_cap' or x['repo_bytes'] <= r['cap_bytes']))
    hard_by = {r['budget_string']: r for r in HARD}; hist_by = {r['budget_string']: r for r in HIST}
    METRICS = {'archived_identity_matches': {'historical_box': [sum(bool(r['arch_matches_archive']) for r in HIST)]},
               'feasible_target_count': {'hard_cap_grid': [sum(hard_by[b]['source_row'] is not None for b in PRIMARY)],
                                         'archived_grid': [sum(bool(hist_by[b].get('archive_arch', {}).get('feasible_hard_cap')) for b in PRIMARY)]}}
    MAN = dict(prereg='rloop/experiments/E-0021/prereg.md', script_sha256=sha(os.path.abspath(__file__)), host=os.uname().nodename,
               slurm_job_id=os.environ.get('SLURM_JOB_ID'), cwd=os.getcwd(), provenance=provenance(), fixtures=FX, integrity=INT,
               historical=HIST, hard_cap=HARD, verification=dict(n=len(VER), all_ok=all(VER)), metrics=METRICS)
    json.dump(MAN, open(f'{A.out}/grid_cap_manifest.json', 'w'), indent=1)
    json.dump(METRICS, open(f'{A.out}/metrics.json', 'w'), indent=1)
    json.dump([dict(row=x['row'], J=x['J'], repo_bytes=x['repo_bytes'], arch_sha256=ahash(x['a'])) for x in rows], open(f'{A.out}/grid_rows.json', 'w'))
    cols = ['rule', 'budget_string', 'cap_bytes', 'eligible_count', 'eligible_unique_archs', 'source_row', 'arch_sha256', 'stored_J', 'repo_bytes', 'slack_bytes',
            'arch_matches_archive', 'score_matches_archive', 'band_count_matches_archive', 'min_grid_cost_bytes', 'byte_shortfall']
    with open(f'{A.out}/selections.csv', 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(cols + list(CONVS) + ['archive_row', 'archive_repo_bytes', 'archive_slack_bytes', 'archive_feasible_hard_cap'])
        for r in HIST + HARD:
            rc = r.get('recount_bytes_by_convention') or {}; aa = r.get('archive_arch') or {}
            w.writerow([r.get(c) for c in cols] + [rc.get(k) for k in CONVS] + [aa.get('row'), aa.get('repo_bytes'), aa.get('slack_bytes'), aa.get('feasible_hard_cap')])
    print('metrics', json.dumps(METRICS), 'verification', all(VER), flush=True)

if __name__ == '__main__':
    main()
