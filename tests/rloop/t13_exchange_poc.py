"""T13 / E-0039 (rloop iter 120, S7): compound byte-balanced exchanges vs ordinary proposals + greedy cap-fill (CPU stage).
Incumbent: the archived s0le pick at 5.762 GiB (archs.csv idx 6), bytes recounted with e0013_frame.memory (= utils/func.compute_memory).
Compound operator: for every legal one-bit weight upgrade (one linear of one layer, 2->3 or 3->4 bits; delta dw > 0) enumerate every
set of 1..4 byte-DECREASING key/value cache option changes on DISTINCT role-layer slots whose deltas sum to exactly -dw (net bytes 0,
endpoint bytes == incumbent bytes). Join: meet-in-the-middle on byte deltas (singles + disjoint pairs indexed by sum).
Rival arm: seeded ordinary proposals (one weight upgrade + 1..4 random cache option changes), kept only if bytes <= target, then greedy
positive-byte repair: repeatedly apply the largest positive single-slot change that fits the target, keeps the upgraded weight slot,
and keeps the number of edited slots <= 5 (1 weight + 4 cache); ties by canonical slot then option order.
Matching: a repaired endpoint is matched to a compound endpoint with the same upgraded slot, final K and V edit counts and bytes.
If certified compound support is empty, both arms keep the common incumbent -> exact-zero contrast, certificate persisted, no GPU.
    python3 -u tests/rloop/t13_exchange_poc.py [--smoke] --cap 5.762 --seed 119 [--out DIR]"""
import argparse, csv, hashlib, itertools, json, math, os, random, resource, sys, time
from collections import defaultdict
from functools import reduce
T0 = time.time()
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import e0013_frame as F
ap = argparse.ArgumentParser(); ap.add_argument('--smoke', action='store_true'); ap.add_argument('--cap', type=float, default=5.762)
ap.add_argument('--seed', type=int, default=119); ap.add_argument('--n_pairs', type=int, default=8); ap.add_argument('--max_cache', type=int, default=4)
ap.add_argument('--out', default=None)
a = ap.parse_args()
ROOT = '/NAS/SJ/actquant' if os.path.isdir('/NAS/SJ/actquant/rloop') else '/home1/leesangjun/SJ/actquant'
OUT = a.out or os.path.join(ROOT, 'rloop/experiments/E-0039/results', 'smoke' if a.smoke else 'cert'); os.makedirs(OUT, exist_ok=True)
ARCHS = os.path.join(HERE, '..', '..', 'save/awq_table/2611231600_Qwen3-8B_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_s0le/archs.csv')
csv.field_size_limit(10 ** 9)
MAXE = 1 + a.max_cache                                  # total edit-count limit (slots differing from the incumbent)


# ---------------- exact join (generic: items = (delta, slot, tag)) ----------------
def join(target, items, kmax):
    """all sets of 1..kmax items on distinct slots with sum(delta) == -target (items have delta < 0). Meet-in-the-middle:
    k=1 single lookup; k=2 single + single; k=3 single + disjoint pair; k=4 disjoint pair + disjoint pair. Returns sorted canonical sets."""
    need = -target; by1 = defaultdict(list)
    for i, it in enumerate(items): by1[it[0]].append(i)
    pairs = defaultdict(list)
    if kmax >= 2:
        for i, j in itertools.combinations(range(len(items)), 2):
            if items[i][1] != items[j][1]: pairs[items[i][0] + items[j][0]].append((i, j))
    sols = set()
    if kmax >= 1:
        for i in by1.get(need, []): sols.add((i,))
    if kmax >= 2:
        for p in pairs.get(need, []): sols.add(p)
    if kmax >= 3:
        for d, ids in by1.items():
            for p in pairs.get(need - d, []):
                for i in ids:
                    s = {items[i][1], items[p[0]][1], items[p[1]][1]}
                    if len(s) == 3: sols.add(tuple(sorted((i,) + p)))
    if kmax >= 4:
        for d, ps in pairs.items():
            for q in pairs.get(need - d, []):
                for p in ps:
                    ix = set(p) | set(q)
                    if len(ix) == 4 and len({items[i][1] for i in ix}) == 4: sols.add(tuple(sorted(ix)))
    return sorted(sols)


def exhaustive(target, items, kmax):
    out = []
    for k in range(1, kmax + 1):
        for c in itertools.combinations(range(len(items)), k):
            if len({items[i][1] for i in c}) == k and sum(items[i][0] for i in c) == -target: out.append(c)
    return sorted(out)


# ---------------- 1. known-answer fixture ----------------
FIX_ITEMS = [(-1, 'c0', 'a'), (-1, 'c1', 'b'), (-3, 'c2', 'c')]
fj = join(5, FIX_ITEMS, 4); fe = exhaustive(5, FIX_ITEMS, 4)
fix_by_k = {k: [s for s in fj if len(s) == k] for k in (1, 2, 3, 4)}
fixture = dict(weight_delta=5, cache_deltas=[-1, -1, -3], join_solutions=[list(s) for s in fj], exhaustive_solutions=[list(s) for s in fe],
               join_equals_exhaustive=fj == fe, three_change_found=fix_by_k[3] == [(0, 1, 2)], no_one_or_two=not fix_by_k[1] and not fix_by_k[2])
# extra random cross-checks of the join vs exhaustive (small menus with repeated slots)
rr = random.Random(a.seed); xchk = []
for t in range(200):
    n = rr.randint(3, 9); its = [(-rr.randint(1, 6), f's{rr.randint(0, 5)}', i) for i in range(n)]; tg = rr.randint(1, 14)
    xchk.append(join(tg, its, 4) == exhaustive(tg, its, 4))
fixture['random_crosschecks'] = dict(n=len(xchk), all_equal=all(xchk))
fixture['pass'] = bool(fixture['join_equals_exhaustive'] and fixture['three_change_found'] and fixture['no_one_or_two'] and all(xchk))
print(f'[t13] fixture: join {fj} exhaustive {fe} pass={fixture["pass"]} (random cross-checks {sum(xchk)}/{len(xchk)})', flush=True)
assert fixture['pass'], 'fixture failed'

# ---------------- 2. incumbent ----------------
cfg = F.load_cfg(); comps = F.components(cfg)
rows = list(csv.DictReader(open(ARCHS)))
cand = [r for r in rows if abs(float(r['budget']) - a.cap) < 1e-9]; assert len(cand) == 1, ('incumbent not unique', len(cand))
inc_row = cand[0]; inc = json.loads(inc_row['arch_json']); inc_bytes = F.memory(cfg, inc); cap_b = F.budget_bytes(a.cap)
assert inc_bytes <= cap_b
ARCH_HASHES = {F.arch_key(json.loads(r['arch_json'])): r['idx'] for r in rows}
inc_hash = F.arch_key(inc)
print(f'[t13] incumbent idx {inc_row["idx"]} hash {inc_hash[:16]} bytes {inc_bytes} ({inc_bytes / 2 ** 30:.6f} GiB; archived {inc_row["memory_gib"]}) '
      f'cap {cap_b} slack {cap_b - inc_bytes}', flush=True)


def get(arch, slot):
    if slot[0] == 'w': return arch['q']['w'][slot[1]][slot[2]]
    tg, l = slot[1], slot[2]; return (arch['q'][tg][l][0], arch['q'][tg][l][1], arch['p'][tg][l])


def put(arch, slot, opt):
    if slot[0] == 'w': arch['q']['w'][slot[1]][slot[2]] = opt
    else: tg, l = slot[1], slot[2]; arch['q'][tg][l] = [opt[0], opt[1]]; arch['p'][tg][l] = opt[2]


def cost(slot, opt):
    return F.w_cost(cfg, slot[1], opt) if slot[0] == 'w' else F.kv_cost(cfg, slot[1], *opt)


W_SLOTS = [('w', lin, l) for lin in cfg['linear'] for l in range(F.L)]
C_SLOTS = [('c', tg, l) for tg in ('k', 'v') for l in range(F.L)]
C_OPTS = [(b, g, p) for (b, g) in F.KV_BITS_GS for p in F.PRUNE]
SLOT_ORD = {s: i for i, s in enumerate(W_SLOTS + C_SLOTS)}
ups = []                                                 # legal one-bit weight upgrades
for s in W_SLOTS:
    b = get(inc, s)
    if b + 1 in F.W_ORDER: ups.append((s, b + 1, cost(s, b + 1) - cost(s, b)))
dec = []                                                 # byte-decreasing cache option changes
for s in C_SLOTS:
    c0 = cost(s, get(inc, s))
    for o in C_OPTS:
        d = cost(s, o) - c0
        if d < 0: dec.append((d, s, o))
g96 = reduce(math.gcd, [-d for d, _, _ in dec])
print(f'[t13] {len(ups)} legal one-bit weight upgrades (distinct deltas {sorted({u[2] for u in ups})}), {len(dec)} byte-decreasing cache changes, '
      f'gcd of cache deltas {g96}', flush=True)

# ---------------- 3. compound support (exact join per distinct upgrade delta; slots of the upgrade never collide with cache slots) -------
t_join = time.time(); support = {}
for dw in sorted({u[2] for u in ups}):
    support[dw] = join(dw, dec, a.max_cache)
    print(f'[t13] upgrade delta +{dw}: {len(support[dw])} exact compensations (<= {a.max_cache} cache changes)', flush=True)
t_join = time.time() - t_join
# independent relaxation: value-level reachability ignoring slot distinctness (a superset); empty => support empty
vals = sorted({-d for d, _, _ in dec}); reach = {0: 0}
frontier = {0}
for k in range(1, a.max_cache + 1):
    frontier = {x + v for x in frontier for v in vals}
    for x in frontier: reach.setdefault(x, k)
relax = {dw: (dw in reach) for dw in support}
compound = []
for (s, nb, dw) in ups:
    for sol in support[dw]:
        e = json.loads(json.dumps(inc)); put(e, s, nb)
        for i in sol: put(e, dec[i][1], dec[i][2])
        compound.append(dict(up=s, arch=e))
for c in compound:
    c['bytes'] = F.memory(cfg, c['arch']); assert c['bytes'] == inc_bytes, 'compound endpoint not byte-exact'
cert_empty = len(compound) == 0
assert cert_empty == (not any(relax.values()) or cert_empty), 'relaxation inconsistent'
cert = dict(empty_support=cert_empty, n_compound_endpoints=len(compound), per_upgrade_delta={str(k): len(v) for k, v in support.items()},
            value_relaxation_reachable={str(k): v for k, v in relax.items()}, n_reachable_sums_le4=len(reach) - 1, cache_delta_gcd=g96,
            upgrade_deltas_mod_gcd={str(dw): dw % g96 for dw in support}, join_seconds=t_join)
print(f'[t13] CERTIFICATE compound support empty = {cert_empty}; value relaxation reachable = {relax}', flush=True)

# ---------------- 4. ordinary proposals + greedy cap-fill (seeded, hash-sorted, locked) ----------------
rng = random.Random(a.seed); target = inc_bytes


def edits(e):
    d = [s for s in W_SLOTS + C_SLOTS if get(e, s) != get(inc, s)]
    return d, sum(s[0] == 'c' and s[1] == 'k' for s in d), sum(s[0] == 'c' and s[1] == 'v' for s in d)


def repair(e, up, cur):
    steps = []
    while True:
        ed, _, _ = edits(e); eds = set(ed); best = None
        for s in W_SLOTS + C_SLOTS:
            if s == up[0]: continue                          # preserve the shared weight upgrade
            if s not in eds and len(ed) + 1 > MAXE: continue
            o0 = get(e, s); c0 = cost(s, o0)
            for k, o in enumerate(F.W_ORDER if s[0] == 'w' else C_OPTS):
                d = cost(s, o) - c0
                if d <= 0 or cur + d > target: continue
                key = (-d, SLOT_ORD[s], k)
                if best is None or key < best[0]: best = (key, s, o, d)
        if best is None: return steps, cur
        _, s, o, d = best; put(e, s, o); cur += d; steps.append(dict(slot=list(s), option=o, delta=d, bytes_after=cur))


ordinary = []; seen = set(); tries = 0
while len(ordinary) < (1 if a.smoke else a.n_pairs) and tries < 200000:
    tries += 1; up = rng.choice(ups); e = json.loads(json.dumps(inc)); put(e, up[0], up[1])
    k = rng.randint(1, a.max_cache); prop = []
    for s in rng.sample(C_SLOTS, k):
        o = rng.choice([o for o in C_OPTS if o != get(inc, s)]); put(e, s, o); prop.append(dict(slot=list(s), option=o, delta=cost(s, o) - cost(s, get(inc, s))))
    b0 = F.memory(cfg, e)
    if b0 > target: continue                             # feasibility filter
    h0 = F.arch_key(e)
    if h0 in seen: continue
    seen.add(h0)
    steps, b1 = repair(e, up, b0); assert b1 == F.memory(cfg, e)
    ed, nk, nv = edits(e)
    ordinary.append(dict(upgrade=dict(slot=list(up[0]), to_bits=up[1], delta=up[2]), proposal_edits=prop, proposal_bytes=b0, repair_steps=steps,
                         final_bytes=b1, final_slack_to_target=target - b1, final_slack_to_cap=cap_b - b1, n_edits=len(ed), k_edits=nk, v_edits=nv,
                         hash=F.arch_key(e), archive_match=ARCH_HASHES.get(F.arch_key(e)), arch=e))
ordinary.sort(key=lambda r: r['hash'])                   # locked hash-sorted schedule
# matching to compound endpoints (same upgraded slot, K/V edit counts, bytes)
cidx = defaultdict(list)
for c in compound:
    _, nk, nv = edits(c['arch']); cidx[(tuple(c['up']), nk, nv, c['bytes'])].append(F.arch_key(c['arch']))
for r in ordinary:
    r['matched_compound'] = cidx.get((tuple(r['upgrade']['slot']), r['k_edits'], r['v_edits'], r['final_bytes']), [])
n_match = sum(bool(r['matched_compound']) for r in ordinary)
eff = 0 if cert_empty else min(a.n_pairs, n_match)
print(f'[t13] ordinary schedule: {len(ordinary)} feasible proposals after {tries} draws; repaired slack to target '
      f'{[r["final_slack_to_target"] for r in ordinary]}; repair steps {[len(r["repair_steps"]) for r in ordinary]}; matched {n_match}', flush=True)
for r in ordinary:
    print(f'[t13]   repaired {r["hash"][:16]} up {r["upgrade"]["slot"]}->{r["upgrade"]["to_bits"]} (+{r["upgrade"]["delta"]}) proposal '
          f'{[(x["slot"], x["delta"]) for x in r["proposal_edits"]]} repair {[(x["slot"], x["option"], x["delta"]) for x in r["repair_steps"]]} '
          f'final bytes {r["final_bytes"]} slack {r["final_slack_to_target"]} edits {r["n_edits"]} (K {r["k_edits"]}, V {r["v_edits"]}) archive {r["archive_match"]}', flush=True)

# ---------------- 5. decision path ----------------
if cert_empty:
    path = 'empty_support_certificate'; lock = dict(compound_pick=inc_hash, repaired_pick=inc_hash, identical=True)
    bounds = dict(macro_delta_lower_pp=0.0, macro_delta_upper_pp=0.0)
elif n_match == 0:
    path = 'HOLD_unmatched'; lock = None; bounds = None
else:
    path = 'needs_gpu_scoring'; lock = None; bounds = None
res = dict(experiment='E-0039', smoke=a.smoke, seed=a.seed, cap_gib=a.cap, cap_bytes=cap_b, target_bytes=target, edit_limit=MAXE,
           incumbent=dict(idx=inc_row['idx'], hash=inc_hash, bytes=inc_bytes, archived_memory_gib=inc_row['memory_gib'], recount_gib=inc_bytes / 2 ** 30,
                          slack_to_cap=cap_b - inc_bytes, archive_match=ARCH_HASHES.get(inc_hash)),
           n_weight_upgrades=len(ups), n_cache_decreases=len(dec), fixture=fixture, certificate=cert,
           compound_endpoints=[dict(hash=F.arch_key(c['arch']), up=list(c['up']), bytes=c['bytes']) for c in compound],
           ordinary_schedule=[{k: v for k, v in r.items() if k != 'arch'} for r in ordinary], n_matched=n_match, effective_pairs=eff,
           path=path, lock=lock, bounds=bounds, calibration_score=None,
           calibration_note='no matched compound/repaired pair exists, so no endpoint is scored (prereg: score only when a matched pair exists)',
           elapsed_s=time.time() - T0, peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, peak_device_memory=None,
           host=os.uname().nodename, slurm_job_id=os.environ.get('SLURM_JOB_ID'))
json.dump(res, open(os.path.join(OUT, 'result.json'), 'w'), indent=1, default=list)
json.dump([dict(hash=r['hash'], arch=r['arch']) for r in ordinary], open(os.path.join(OUT, 'ordinary_archs.json'), 'w'))
print(f'[t13] PATH {path}; bounds {bounds}; elapsed {res["elapsed_s"]:.1f}s; wrote {OUT}/result.json', flush=True)
