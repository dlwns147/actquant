"""E-0038 fix round (audit_1, class D): matched-arm rerank with canonical endpoints fixed BEFORE permutation.

Defect in the reference rank step (tests/rloop/t13_dependency_poc.py, phase_rank; not edited): the stratum held only
(source role, receiver role, sep bin, source band, receiver band, OLD weight bits, OLD cache bits), and each edge's endpoint
(partner pair s2, t2) was chosen after permutation. Edges with different swap signatures therefore exchanged scores
(edge 956: w 2->3, cache (2,128,0)->(3,128,0) gave its score to edge 954: w 2->4, cache (2,128,64)->(2,128,0)).

Fix: (1) each edge's canonical endpoint = partner pair (s2, t2) with the smallest canonical arch hash (same rule as the
reference edge_endpoint), computed for every edge before any permutation; (2) stratum = (source role, receiver role, sep bin,
source band, receiver band, w_old, w_new, full kv_old option (bits, group, residual), full kv_new option); (3) seeded
(118) permutation of measured scores within these strata, same RNG procedure as the reference; (4) top 8 edges with distinct
endpoints per arm, exact score ties broken by endpoint hash. The dependency arm uses the measured scores (unchanged rule).

Phases: --phase rank  -> results/rank_v2/{rank.json, endpoints.json}, results/obj_v2/rank/endpoints.json (endpoints without
                         an objective record), results/smoke/obj_v2/rank/endpoints.json (one endpoint WITH a record, repro check)
        --phase lock  -> results/lock_v2/{lock.json, cfgs.json} (old results/lock/ kept)
Run from the search dir (cwd /NAS/SJ/actquant/search in the container)."""
import argparse, collections, csv, glob, json, os, random, sys, time
SROOT = os.getcwd(); sys.path.insert(0, os.path.join(SROOT, 'tests', 'rloop'))
import e0013_frame as F
csv.field_size_limit(10 ** 9)
ap = argparse.ArgumentParser()
ap.add_argument('--phase', required=True); ap.add_argument('--cap', type=float, default=5.762)
ap.add_argument('--seed', type=int, default=118); ap.add_argument('--res', required=True)
a = ap.parse_args()
RES = a.res; T0 = time.time()
S0LE = 'save/awq_table/2611231600_Qwen3-8B_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_s0le/archs.csv'
STATS = 'save/awq_table/bo3/Qwen3-8B_eps_moo4_keep/iter_200.stats'
L = 36; K_PICK = 8
cfg = F.load_cfg()


def P(*x): print(f'[rerank_v2 {time.time() - T0:7.1f}s]', *x, flush=True)
def wjson(p, o):
    os.makedirs(os.path.dirname(p), exist_ok=True); json.dump(o, open(p, 'w'), indent=1, default=str)
def band(l): return l // 9
def sepbin(d): return 0 if d <= 3 else 1 if d <= 8 else 2 if d <= 17 else 3
def kv_opts(arch, tg): return [tuple([b, g, p]) for (b, g), p in zip(arch['q'][tg], arch['p'][tg])]


def incumbent():
    rows = [r for r in csv.DictReader(open(S0LE)) if abs(float(r['budget']) - a.cap) < 1e-9]
    assert len(rows) == 1, rows
    arch = json.loads(rows[0]['arch_json']); m = F.memory(cfg, arch); assert m <= F.budget_bytes(a.cap)
    return arch, m


def role_counts(arch):
    c = {r: sorted(collections.Counter(arch['q']['w'][r]).items()) for r in cfg['linear']}
    for tg in 'kv': c[tg] = sorted(collections.Counter(map(str, kv_opts(arch, tg))).items())
    return c


def apply_move(arch, r, s, s2, tg, t, t2):
    b = json.loads(json.dumps(arch))
    w = b['q']['w'][r]; w[s], w[s2] = w[s2], w[s]
    q = b['q'][tg]; q[t], q[t2] = q[t2], q[t]
    p = b['p'][tg]; p[t], p[t2] = p[t2], p[t]
    return b


def canonical_endpoint(arch, e):
    best = None
    for s2 in e['s2s']:
        for t2 in e['t2s']:
            b = apply_move(arch, e['r'], e['s'], s2, e['tg'], e['t'], t2); h = F.arch_key(b)
            if best is None or h < best[0]: best = (h, s2, t2, b)
    return best


def phase_rank():
    arch, m0 = incumbent(); menu = json.load(open(f'{RES}/menu/menu.json')); edges = menu['edges']
    assert F.arch_key(arch) == menu['incumbent_hash']
    score = {}
    for f in sorted(glob.glob(f'{RES}/trace/shard_*.jsonl')):
        for x in open(f): r = json.loads(x); score[r['eid']] = r['score']
    assert all(e['eid'] in score for e in edges), 'untraced edges'
    # 1) canonical endpoint per edge, before any permutation
    ep = {}
    for i, e in enumerate(edges):
        h, s2, t2, b = canonical_endpoint(arch, e)
        w = arch['q']['w'][e['r']]; o = kv_opts(arch, e['tg'])
        sig = dict(w_old=w[e['s']], w_new=w[s2], kv_old=list(o[e['t']]), kv_new=list(o[t2]))
        strat = (e['r'], e['tg'], sepbin(e['t'] - e['s']), band(e['s']), band(e['t']), sig['w_old'], sig['w_new'], o[e['t']], o[t2])
        ep[e['eid']] = dict(arch_hash=h, s2=s2, t2=t2, arch=b, sig=sig, stratum_v2='|'.join(map(str, strat)))
        if i % 200 == 0: P('endpoints', i, '/', len(edges))
    # 2) seeded permutation within v2 strata (same RNG procedure as the reference permute_scores)
    rng = random.Random(a.seed); by = collections.defaultdict(list)
    for e in edges: by[ep[e['eid']]['stratum_v2']].append(e['eid'])
    perm, src = {}, {}
    for k in sorted(by):
        ids = sorted(by[k]); sh = ids[:]; rng.shuffle(sh)
        for i, j in zip(ids, sh): perm[i] = score[j]; src[i] = j
    # sanity: every score exchange stays inside an identical full signature
    viol = [(i, j) for i, j in src.items() if ep[i]['stratum_v2'] != ep[j]['stratum_v2']]
    assert not viol, viol[:5]

    def pick(sc):
        groups = collections.defaultdict(list)
        for e in edges: groups[sc[e['eid']]].append(e)
        out, seen = [], set()
        for v in sorted(groups, reverse=True):
            for e in sorted(groups[v], key=lambda e: ep[e['eid']]['arch_hash']):
                d = ep[e['eid']]
                if d['arch_hash'] in seen: continue
                seen.add(d['arch_hash'])
                out.append(dict(eid=e['eid'], score=v, score_source_eid=src[e['eid']] if sc is perm else e['eid'], r=e['r'], s=e['s'],
                                s2=d['s2'], tg=e['tg'], t=e['t'], t2=d['t2'], arch_hash=d['arch_hash'], arch=d['arch'],
                                signature=dict(**d['sig'], stratum_v2=d['stratum_v2'], stratum_v1=e['stratum'])))
                if len(out) == K_PICK: return out
        return out
    dep, mat = pick(score), pick(perm)
    stats = json.load(open(STATS)); hist = set()
    for ent in stats.get('archive', []) + stats.get('candidates', []):
        try: hist.add(F.arch_key(ent[0]))
        except Exception: pass
    s0 = {F.arch_key(json.loads(r['arch_json'])) for r in csv.DictReader(open(S0LE))}
    old = {}
    for x in open(f'{RES}/objective/objective.jsonl'): r = json.loads(x); old[r['arch_hash']] = r
    old_rank = json.load(open(f'{RES}/rank/rank.json'))
    old_names = {}
    for p in old_rank['picks']: old_names.setdefault(p['arch_hash'], p['name'])   # 12-04 name; dependency name first
    rows = []
    for arm, lst in (('dependency', dep), ('matched', mat)):
        for k, p in enumerate(lst):
            b = p['arch']; mb = F.memory(cfg, b)
            ed = sum(x != y for r in cfg['linear'] for x, y in zip(arch['q']['w'][r], b['q']['w'][r])) + \
                sum(x != y for tg in 'kv' for x, y in zip(kv_opts(arch, tg), kv_opts(b, tg)))
            srcsig = ep[p['score_source_eid']]['stratum_v2']
            rows.append(dict(arm=arm, rank=k, name=old_names.get(p['arch_hash'], f'{arm[:3]}v2_{k}'), bytes=mb, bytes_equal=mb == m0,
                             counts_equal=role_counts(b) == role_counts(arch), under_cap=mb <= F.budget_bytes(a.cap), edit_distance=ed,
                             archive_hit=p['arch_hash'] in hist, s0le_hit=p['arch_hash'] in s0, objective_record=p['arch_hash'] in old,
                             score_source_same_signature=srcsig == p['signature']['stratum_v2'],
                             **{q: v for q, v in p.items() if q != 'arch'}))
    inc_h = F.arch_key(arch)
    endpoints = {inc_h: dict(name='incumbent', arch=arch, arch_hash=inc_h)}
    for r, p in zip(rows, dep + mat): endpoints.setdefault(p['arch_hash'], dict(name=r['name'], arch=p['arch'], arch_hash=p['arch_hash']))
    ssz = collections.Counter(len(v) for v in by.values())
    old_mat = [p['arch_hash'] for p in old_rank['picks'] if p['arm'] == 'matched']
    old_dep = [p['arch_hash'] for p in old_rank['picks'] if p['arm'] == 'dependency']
    out = dict(seed=a.seed, n_edges=len(edges), strata_v1=len({e['stratum'] for e in edges}), strata_v2=len(by),
               singleton_strata_v2=ssz.get(1, 0), stratum_size_hist_v2=dict(sorted(ssz.items())),
               fixed_point_edges=sum(src[e['eid']] == e['eid'] for e in edges),
               fixed_point_scores=sum(perm[e['eid']] == score[e['eid']] for e in edges),
               n_distinct_canonical_endpoints=len({d['arch_hash'] for d in ep.values()}),
               dependency_picks_unchanged=[p['arch_hash'] for p in dep] == old_dep,
               matched_overlap_with_v1=len(set(old_mat) & {p['arch_hash'] for p in mat}),
               shared_endpoints_between_arms=len({p['arch_hash'] for p in dep} & {p['arch_hash'] for p in mat}),
               all_bytes_equal=all(r['bytes_equal'] for r in rows), all_counts_equal=all(r['counts_equal'] for r in rows),
               all_under_cap=all(r['under_cap'] for r in rows), all_score_sources_same_signature=all(r['score_source_same_signature'] for r in rows),
               hold=len(dep) < K_PICK or len(mat) < K_PICK, picks=rows)
    wjson(f'{RES}/rank_v2/rank.json', out)
    wjson(f'{RES}/rank_v2/endpoints.json', list(endpoints.values()))
    wjson(f'{RES}/rank_v2/edge_strata_v2.json', {e['eid']: dict(stratum_v2=ep[e['eid']]['stratum_v2'], arch_hash=ep[e['eid']]['arch_hash'],
                                                                 score=score[e['eid']], perm_score=perm[e['eid']], perm_source=src[e['eid']])
                                                  for e in edges})
    missing = [e for e in endpoints.values() if e['arch_hash'] not in old]
    wjson(f'{RES}/obj_v2/rank/endpoints.json', missing)
    have = [e for e in endpoints.values() if e['arch_hash'] in old and e['name'] != 'incumbent']
    wjson(f'{RES}/smoke/obj_v2/rank/endpoints.json', have[-1:])
    for d in (f'{RES}/obj_v2', f'{RES}/smoke/obj_v2'):
        if not os.path.exists(f'{d}/menu'): os.symlink(os.path.relpath(f'{RES}/menu', d), f'{d}/menu')
    P('dep', [(r['name'], round(r['score'], 5)) for r in rows if r['arm'] == 'dependency'])
    P('mat', [(r['name'], r['eid'], r['score_source_eid'], round(r['score'], 5)) for r in rows if r['arm'] == 'matched'])
    P('strata_v2', len(by), 'missing objective records', [e['name'] for e in missing], 'smoke endpoint', [e['name'] for e in have[-1:]],
      'hold', out['hold'])


def phase_lock():
    rk = json.load(open(f'{RES}/rank_v2/rank.json')); eps = {e['arch_hash']: e for e in json.load(open(f'{RES}/rank_v2/endpoints.json'))}
    obj = {}
    for fo in (f'{RES}/objective/objective.jsonl', f'{RES}/obj_v2/objective/objective.jsonl'):
        if os.path.exists(fo):
            for x in open(fo): r = json.loads(x); r['record'] = fo.split('/results/')[-1]; obj.setdefault(r['arch_hash'], r)
    inc = next(h for h, e in eps.items() if e['name'] == 'incumbent')
    lock = {}
    for arm in ('dependency', 'matched'):
        cands = [inc] + [p['arch_hash'] for p in rk['picks'] if p['arm'] == arm]
        miss = [eps[h]['name'] for h in cands if h not in obj]
        if miss or len(cands) < K_PICK + 1:
            lock[arm] = dict(hold=True, missing=miss, n_cands=len(cands)); continue
        best = min(cands, key=lambda h: (obj[h]['jsd'], h))
        lock[arm] = dict(arch_hash=best, name=eps[best]['name'], jsd=obj[best]['jsd'],
                         candidates=[(eps[h]['name'], obj[h]['jsd'], obj[h]['record']) for h in cands])
    lock['hold'] = any(lock[x].get('hold') for x in ('dependency', 'matched'))
    if not lock['hold']:
        lock['identical_picks'] = lock['dependency']['arch_hash'] == lock['matched']['arch_hash']
    lock['rank'] = 'rank_v2 (canonical endpoint before permutation, full old/new option signature in stratum, seed %d)' % a.seed
    lock['supersedes'] = 'results/lock/lock.json (12-04, kept)'
    lock['t_locked'] = time.strftime('%Y-%m-%dT%H:%M:%S'); lock['verdict_labels_read_before_lock'] = False
    wjson(f'{RES}/lock_v2/lock.json', lock)
    if not lock['hold']:
        cf = [dict(name=f'{arm}_pick', arch=eps[lock[arm]['arch_hash']]['arch']) for arm in ('dependency', 'matched')]
        if lock['identical_picks']: cf = cf[:1]
        wjson(f'{RES}/lock_v2/cfgs.json', cf)
    P('LOCK_V2', json.dumps({k: (v.get('name'), v.get('jsd')) if isinstance(v, dict) else v for k, v in lock.items()}))


dict(rank=phase_rank, lock=phase_lock)[a.phase]()
