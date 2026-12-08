"""E-0023 prep (CPU): lock the four configurations (hard-cap grid rows 344 / 89 from E-0021 selections.csv + knapsack finals rows 7 / 13),
verify architecture hashes and repository memory against the caps, verify the 600-item panel (100 clusters/task, first 100 of panel_order,
unique, none in the reserved split), and write --cfgs JSONs and a frozen manifest.
Run from the search root:  python3 -u <this> --out <E-0023/results/prep> [--smoke_json /tmp/t12_grid_smoke.json]"""
import argparse, csv, hashlib, json, math, os, sys
from decimal import Decimal
sys.path.insert(0, os.path.join(os.getcwd(), 'tests', 'rloop'))
import e0013_frame as F

ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--smoke_json', default='')
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
SEL = '../rloop/experiments/E-0021/results/selections.csv'
STATS = 'save/awq_table/rescored/Qwen3-8B_seed_grid512_gjsdlogkeep_reg/iter_0.stats'
KN = 'save/awq_table/2611101700_Qwen3-8B_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_finals/archs.csv'
PANEL = '../rloop/experiments/E-0013/results/panel/panel_items.jsonl'; SPLIT = '../rloop/experiments/E-0013/results/panel/split.json'
FRESH = '../rloop/experiments/E-0013/results/fresh/fresh_keys.json'
TASKS = ['json_kv', 'kilt_nq', 'kilt_triviaqa', 'kilt_hotpotqa', 'icl_banking77', 'icl_clinic150']
BUD = {'5.155': dict(grid_row=344, knap=7, expect_grid_bytes=5533326336), '5.762': dict(grid_row=89, knap=13, expect_grid_bytes=None)}

def fsha(p): return hashlib.sha256(open(p, 'rb').read()).hexdigest()
def ahash(x): return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()
def cap_bytes(b): return int(math.floor(Decimal(b) * 2 ** 30))

fails = []
def check(ok, msg):
    print(('[ok] ' if ok else '[FAIL] ') + msg, flush=True)
    if not ok: fails.append(msg)

sel = {(r['rule'], r['budget_string']): r for r in csv.DictReader(open(SEL))}
arch = json.load(open(STATS))['archive']
kn = {r['idx']: json.loads(r['arch_json']) for r in csv.DictReader(open(KN))}
fcfg = F.load_cfg()
CFGS, MAN = {}, dict(sources={p: fsha(p) for p in [SEL, STATS, KN, PANEL, SPLIT, FRESH, 'tests/rloop/e0013_score2.py', 'tests/rloop/e0013_frame.py', 'config/qwen3.json']}, configs={})
for b, d in BUD.items():
    cap = cap_bytes(b); r = sel[('hard_cap', b)]
    check(int(r['source_row']) == d['grid_row'], f'{b}: selections.csv hard_cap source_row {r["source_row"]} == {d["grid_row"]}')
    check(int(r['cap_bytes']) == cap, f'{b}: cap {cap} == selections cap {r["cap_bytes"]}')
    g = arch[d['grid_row']][0]; gh = ahash(g); gm = F.memory(fcfg, g)
    check(gh == r['arch_sha256'], f'{b}: grid row {d["grid_row"]} arch sha {gh[:12]} == locked {r["arch_sha256"][:12]}')
    check(gm == int(float(r['repo_bytes'])), f'{b}: grid memory {gm} == locked repo_bytes {r["repo_bytes"]}')
    if d['expect_grid_bytes']: check(gm == d['expect_grid_bytes'], f'{b}: grid memory {gm} == prereg {d["expect_grid_bytes"]}')
    check(gm <= cap, f'{b}: grid memory {gm} <= cap {cap} (slack {cap - gm})')
    k = kn[str(d['knap'])]; km = F.memory(fcfg, k)
    check(km <= cap, f'{b}: knap{d["knap"]} memory {km} <= cap {cap} (slack {cap - km})')
    check(gh != ahash(k), f'{b}: grid and knapsack architectures differ')
    for name, ar, mem, src in [(f'grid{d["grid_row"]}', g, gm, f'{STATS}#archive[{d["grid_row"]}]'), (f'knap{d["knap"]}', k, km, f'{KN}#idx={d["knap"]}')]:
        CFGS[name] = dict(name=name, arch=ar)
        MAN['configs'][name] = dict(budget=b, cap_bytes=cap, memory_bytes=mem, slack_bytes=cap - mem, arch_sha256=ahash(ar), source=src,
                                    arm='grid' if name.startswith('grid') else 'knapsack')

# panel checks
P = [json.loads(x) for x in open(PANEL)]; S = json.load(open(SPLIT)); fresh = json.load(open(FRESH))
def split_hash(k): return hashlib.sha256(('E-0013-split|' + k).encode()).hexdigest()
for t in TASKS:
    rows = sorted([x for x in P if x['task'] == t], key=lambda x: x['rank']); cl = [x['cluster'] for x in rows]
    check(len(cl) == 100 and len(set(cl)) == 100 and [x['rank'] for x in rows] == list(range(100)), f'{t}: 100 unique clusters, ranks 0..99')
    check(cl == S[t]['panel_order'][:100], f'{t}: panel clusters == first 100 of split panel_order')
    keys = sorted(fresh[t], key=split_hash); ne = len(keys) // 3; res = keys[ne:]
    check(hashlib.sha256(json.dumps(sorted(res)).encode()).hexdigest() == S[t]['reserved_sha256'], f'{t}: recomputed reserved set matches reserved_sha256 ({len(res)} reserved)')
    check(not (set(cl) & set(res)), f'{t}: no panel cluster in the reserved split')
qs = {}
for x in P: qs.setdefault(x['cluster'].split('|', 1)[1], set()).add(x['task'])
shared = {q: sorted(v) for q, v in qs.items() if len(v) > 1}
print(f'[prep] underlying queries shared across tasks: {len(shared)}', flush=True)
MAN['shared_queries'] = shared
MAN['panel_manifest_sha256'] = hashlib.sha256(json.dumps([(x['task'], x['rank'], x['cluster']) for x in P]).encode()).hexdigest()

for name, c in CFGS.items(): json.dump([c], open(f'{a.out}/cfg_{name}.json', 'w'))
json.dump(list(CFGS.values()), open(f'{a.out}/cfg_all4.json', 'w'))
if a.smoke_json: json.dump([CFGS['grid344']], open(a.smoke_json, 'w'))
MAN['checks_failed'] = fails
json.dump(MAN, open(f'{a.out}/manifest.json', 'w'), indent=1)
print(f'[prep] configs {list(CFGS)}; failed checks: {len(fails)}', flush=True)
sys.exit(1 if fails else 0)
