"""E-0032 analysis: concordance of long-arm passage-order M vs measured J against archived verdict macro; bootstrap (seed 95, 10000 draws)."""
import json, glob, os, sys, itertools, collections
import numpy as np
SEARCH = '/login2-data/leesangjun/SJ/actquant/search'
NB, DRAWS = 128, 10000
FAM = {'Recall': ['H:json_kv'], 'RAG': ['H:kilt_nq', 'H:kilt_triviaqa', 'H:kilt_hotpotqa', 'H:kilt_popqa'], 'Re-rank': ['H:msmarco_rerank_psg'],
       'ICL': ['H:icl_trec_coarse', 'H:icl_trec_fine', 'H:icl_banking77', 'H:icl_clinic150'], 'SDQA': ['L:qasper'], 'Few-shot': ['L:trec', 'L:triviaqa', 'L:samsum'],
       'Summ': ['L:qmsum', 'L:multi_news'], 'Code': ['L:lcc', 'L:repobench-p']}
TASKS = [t for ts in FAM.values() for t in ts]
BRIDGE = ['H:json_kv', 'L:qasper']
man = json.load(open('results/manifest.json'))['eligible']
# ---- passage-order records ----
recs = collections.defaultdict(dict)
for f in sorted(glob.glob('results/gate/*.jsonl') + glob.glob('results/full/*.jsonl')):
    for l in open(f):
        r = json.loads(l); recs[(r['arm'], r['budget'])][(r['bundle'], r['label_map'], r['presentation'], r['length'])] = r
def ps_arr(key, length):  # [map, bundle] paired score
    d = recs[key]; a = np.full((2, NB), np.nan)
    for (b, m, p, L), r in d.items():
        if p == 'orig' and L == length: a[m, b] = r['paired_score']
    assert not np.isnan(a).any(), (key, length)
    return a
cfgs = []
for e in man:
    k = (e['arm'], e['budget']); cfgs.append(dict(e, key=k, name=f"{e['arm']}@{e['budget']}"))
REF = sys.argv[1] if len(sys.argv) > 1 else 'bf16'   # reference precision: bf16 (round-0 files) or a re-run reference under results/ref_<dtype>/
if REF != 'bf16':
    for f in sorted(glob.glob(f'results/ref_{REF}/*.jsonl')):
        for l in open(f):
            r = json.loads(l); recs[('ref', REF)][(r['bundle'], r['label_map'], r['presentation'], r['length'])] = r
    assert {r['model_dtype'] for r in recs[('ref', REF)].values()} == {dict(fp16='float16', fp32='float32')[REF]}
fp = ps_arr(('fp16', 'fp16') if REF == 'bf16' else ('ref', REF), 'long')
REF_GATE = dict(reference_dtype=REF, long_M_bundles_0_31=float(fp[:, :32].mean()), long_M_128=float(fp.mean()), window=[0.55, 0.97]); REF_GATE['gate_pass'] = 0.55 <= REF_GATE['long_M_bundles_0_31'] <= 0.97
print('reference gate', REF_GATE)
for c in cfgs: c['long'] = ps_arr(c['key'], 'long'); c['short'] = ps_arr(c['key'], 'short')
# ---- verdict items ----
def items(c):
    D, i = f"{SEARCH}/{c['dir']}", c['idx']; o = {}
    for t in TASKS:
        f = f'{D}/m_helmet50_a100/helmet_{i}_len16384/{t[2:]}.jsonl' if t[0] == 'H' else f'{D}/m_lb16k_a100/longbench_{i}/pred/{t[2:]}.jsonl'
        o[t] = {}
        for x in map(json.loads, open(f)):
            if 'score' not in x: continue
            k = CM['helmet_hash'][x['input_sha256']][1] if t[0] == 'H' else CM['lb_id'][x['_id']]   # underlying question cluster (KeyError = unmapped row -> abort)
            o[t][x['input_sha256']] = (100 * float(x['score']), x['generated_tokens']); CK[(t, x['input_sha256'])] = k
    return o
CM = json.load(open('/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0001/results/round1/cluster_map.json')); CK = {}
for c in cfgs: c['items'] = items(c)
budgets = sorted({c['budget'] for c in cfgs}, key=float)
common = {}   # (budget, task) -> sorted list of shas
for b in budgets:
    for t in TASKS:
        s = set.intersection(*[set(c['items'][t]) for c in cfgs if c['budget'] == b]); common[(b, t)] = sorted(s)
# underlying question clusters (E-0001 round1 cluster map: HELMET prompt hash / LongBench _id -> family|normalized query; TREC coarse and fine share
# the 'trec|' family, so a shared TREC question is ONE cluster). One Poisson(1) weight per cluster per draw, applied to every occurrence of that
# cluster in every arm, task and budget; task means are weighted means; task and family weights are fixed by macro().
used = sorted({CK[(t, s_)] for b in budgets for t in TASKS for s_ in common[(b, t)]}); cidx = {k: i for i, k in enumerate(used)}
rng = np.random.default_rng(95)
Cb = rng.multinomial(NB, [1 / NB] * NB, size=DRAWS).astype(float)           # bundle draws
Wc = rng.poisson(1.0, size=(DRAWS, len(used))).astype(float)                # shared verdict-cluster weights
CLUSTER_INFO = dict(n_clusters=len(used), cross_task_clusters=0, per_task={}, zero_weight_task_draws={})
_ct = collections.defaultdict(set)
for b in budgets:
    for t in TASKS:
        for s_ in common[(b, t)]: _ct[CK[(t, s_)]].add(t)
CLUSTER_INFO['cross_task_clusters'] = sum(len(v) > 1 for v in _ct.values()); CLUSTER_INFO['cross_task_examples'] = [[k, sorted(v)] for k, v in _ct.items() if len(v) > 1][:10]
for t in TASKS: CLUSTER_INFO['per_task'][t] = dict(rows={b: len(common[(b, t)]) for b in budgets}, clusters=len({CK[(t, s_)] for b in budgets for s_ in common[(b, t)]}))
def task_means(c, t, b, boot):
    sh = common[(b, t)]; v = np.array([c['items'][t][s][0] for s in sh]); ix = [cidx[CK[(t, s)]] for s in sh]
    if not boot: return np.array([v.mean()])
    w = Wc[:, ix]; den = w.sum(1); CLUSTER_INFO['zero_weight_task_draws'][f'{b}|{t}'] = int((den == 0).sum())
    return (w @ v) / np.where(den == 0, np.nan, den)
# task score arrays [config] -> {task: (1,) or (DRAWS,)}
def build(boot):
    return [{t: task_means(c, t, c['budget'], boot) for t in TASKS} for c in cfgs]
TS0, TSB = build(False), build(True)
def macro(ts): return np.mean([np.mean([ts[t] for t in ts_]) for ts_ in FAM.values()], axis=0) if False else np.mean([np.mean([ts[t] for t in L], axis=0) for L in FAM.values()], axis=0)
def conc(x, y):  # x,y: arrays (..., n) ; higher better both. returns concordance over pairs, half credit for ties in either
    pass
def pair_list():
    P = []
    for b in budgets:
        ids = [i for i, c in enumerate(cfgs) if c['budget'] == b]; P += [(i, j, b) for i, j in itertools.combinations(ids, 2)]
    return P
PAIRS = pair_list(); print('pairs', len(PAIRS), collections.Counter(p[2] for p in PAIRS))
def pair_cred(sa, sb, ma, mb):  # credit per pair: sa/sb = verdict(i),(j); ma/mb = metric(i),(j) (higher better); arrays broadcastable
    sv, sm = np.sign(sa - sb), np.sign(ma - mb)
    return np.where((sv == 0) | (sm == 0), 0.5, (sv == sm).astype(float))
Jn = np.array([c['J'] for c in cfgs])
def metric_M(boot, map_sel):
    out = []
    for c in cfgs:
        a = c['long'][map_sel] if map_sel is not None else c['long'].mean(0)   # per-bundle
        out.append((Cb @ a) / NB if boot else np.array([(BW @ a) / BW.sum()]))
    return out
def gains(boot, task_scores, Ms):
    """returns dict of gains. Ms: list over configs of M arrays."""
    mac = [macro(ts) for ts in task_scores]
    def con(vals, M, sel):
        cr = [pair_cred(vals[i], vals[j], M[i], M[j]) if M is not None else pair_cred(vals[i], vals[j], -Jn[i], -Jn[j]) for i, j, b in PAIRS if sel(b)]
        return np.mean(cr, axis=0)
    allb = lambda b: True
    o = {}
    o['pooled'] = (con(mac, Ms, allb), con(mac, None, allb))
    for b in budgets: o[f'b{b}'] = (con(mac, Ms, lambda x, b=b: x == b), con(mac, None, lambda x, b=b: x == b))
    for t in TASKS:
        vals = [ts[t] for ts in task_scores]; o[f'task:{t}'] = (con(vals, Ms, allb), con(vals, None, allb))
    return o
BW = np.ones(NB)
Mp = metric_M(False, None); Mpb = metric_M(True, None)
G0 = gains(False, TS0, Mp); GB = gains(True, TSB, Mpb)
gain0 = {k: float(v[0][0] - v[1][0]) for k, v in G0.items()}; gainB = {k: v[0] - v[1] for k, v in GB.items()}
conc0 = {k: [float(v[0][0]), float(v[1][0])] for k, v in G0.items()}
# map-specific pooled gains (M from one label map only)
mapg0, mapgB = {}, {}
for m in (0, 1):
    g0 = gains(False, TS0, metric_M(False, m)); gb = gains(True, TSB, metric_M(True, m))
    mapg0[m] = float(g0['pooled'][0][0] - g0['pooled'][1][0]); mapgB[m] = gb['pooled'][0] - gb['pooled'][1]
bridge0 = float(np.mean([gain0[f'task:{t}'] for t in BRIDGE])); bridgeB = np.mean([gainB[f'task:{t}'] for t in BRIDGE], axis=0)
tg = [gain0['b5.155'], gain0['b5.762'], mapg0[0], mapg0[1]]
tgB = np.min([gainB['b5.155'], gainB['b5.762'], mapgB[0], mapgB[1]], axis=0)
lo = lambda x: float(np.nanpercentile(x, 5)); hi = lambda x: float(np.nanpercentile(x, 95))
metrics = dict(pooled_concordance_gain=gain0['pooled'], pooled_lower95=lo(gainB['pooled']), pooled_upper95=hi(gainB['pooled']), minimum_target_or_map_gain=float(min(tg)),
               bridge_gain=bridge0, bridge_upper95=hi(bridgeB))
# ---- FP16 failure signature ----
fpb = (Cb @ fp.mean(0)) / NB if False else (Cb @ fp.mean(0)) / NB
rev = []
for b in budgets:
    ids = [i for i, c in enumerate(cfgs) if c['budget'] == b]; pick = min(ids, key=lambda i: Jn[i])
    for i in ids:
        if i == pick: rev.append(dict(config=cfgs[i]['name'], note='J pick')); continue
        d1 = Mpb[i] - fpb; util = lambda k: np.mean([TSB[k][t] for t in BRIDGE], axis=0)
        d2 = util(pick) - util(i)   # J pick above candidate
        a1 = float(np.nanpercentile(d1, 2.5)); a2 = float(np.nanpercentile(d2, 2.5))
        rev.append(dict(config=cfgs[i]['name'], M_minus_fp16=float(Mp[i][0] - fp.mean()), lower_bonf_M_vs_fp16=a1, util_pick_minus_cand=float(np.mean([TS0[pick][t] for t in BRIDGE]) - np.mean([TS0[i][t] for t in BRIDGE])), lower_bonf_util=a2, detected=bool(a1 > 0 and a2 > 0)))
metrics['fp16_reversal_detected'] = float(any(r.get('detected') for r in rev))
# ---- diagnostics ----
mac0 = [float(macro(ts)[0]) for ts in TS0]
disc = []
for i, j, b in PAIRS:   # discordant on json_kv: generated lengths
    sv = mac0[i] - mac0[j]; sm = Mp[i][0] - Mp[j][0]
    if sv * sm < 0 or ((sv == 0) != (sm == 0)):
        ln = lambda k: float(np.mean([cfgs[k]['items']['H:json_kv'][s][1] for s in common[(b, 'H:json_kv')]]))
        disc.append(dict(budget=b, a=cfgs[i]['name'], b=cfgs[j]['name'], macro_diff=sv, M_diff=sm, jsonkv_gen_tokens_a=ln(i), jsonkv_gen_tokens_b=ln(j)))
# short-arm concordance, per-map unpaired
Ms_short = [np.array([c['short'].mean()]) for c in cfgs]
cs = float(np.mean([pair_cred(mac0[i], mac0[j], Ms_short[i][0], Ms_short[j][0]) for i, j, b in PAIRS]))
tiesM = int(sum(Mp[i][0] == Mp[j][0] for i, j, b in PAIRS)); tiesJ = int(sum(Jn[i] == Jn[j] for i, j, b in PAIRS))
# selected-arm macro differences: argmax M vs argmax(-J) per budget; oracle
sel = {}
for b in budgets:
    ids = [i for i, c in enumerate(cfgs) if c['budget'] == b]
    pj = min(ids, key=lambda i: Jn[i]); pm = max(ids, key=lambda i: Mp[i][0]); orc = max(ids, key=lambda i: mac0[i])
    sel[b] = dict(J_pick=cfgs[pj]['name'], M_pick=cfgs[pm]['name'], oracle=cfgs[orc]['name'], macro_J_pick=mac0[pj], macro_M_pick=mac0[pm], macro_oracle=mac0[orc], M_pick_minus_J_pick=mac0[pm] - mac0[pj], oracle_minus_J_pick=mac0[orc] - mac0[pj])
# raw pair counts
npair = collections.Counter(b for _, _, b in PAIRS)
res = dict(n_configs=len(cfgs), n_pairs=len(PAIRS), pairs_per_budget=dict(npair), metrics=metrics, concordance_M_J_point=conc0, gains_point={k: v for k, v in gain0.items()},
           gains_boot_90ci={k: [lo(v), hi(v)] for k, v in gainB.items()}, bootstrap_clusters=CLUSTER_INFO, reference_gate=REF_GATE, map_gain_point={str(k): v for k, v in mapg0.items()},
           map_gain_boot_90ci={str(k): [lo(v), hi(v)] for k, v in mapgB.items()}, target_min_components=dict(zip(['b5.155', 'b5.762', 'map0', 'map1'], tg)), bridge_boot_90ci=[lo(bridgeB), hi(bridgeB)],
           short_arm_concordance=cs, ties_M=tiesM, ties_J=tiesJ, selection=sel, fp16_signature=rev, fp16_long_M=float(fp.mean()),
           discordant_pairs=disc[:60], n_discordant=len(disc), configs=[dict(name=c['name'], J=c['J'], M_long=float(Mp[i][0]), M_long_map0=float(c['long'][0].mean()), M_long_map1=float(c['long'][1].mean()), M_short=float(c['short'].mean()), macro=mac0[i], memory_bytes=c['memory_bytes'], cap_bytes=c['cap_bytes']) for i, c in enumerate(cfgs)],
           common_items={f'{b}|{t}': len(common[(b, t)]) for b in budgets for t in TASKS})
json.dump(res, open('results/analysis.json', 'w'), indent=1)
json.dump({k: {'passage_order': [v]} for k, v in metrics.items()}, open('results/metrics.json', 'w'), indent=1)
m = json.load(open('results/metrics.json'))
for k in ('pooled_concordance_gain', 'pooled_lower95', 'pooled_upper95', 'minimum_target_or_map_gain', 'bridge_gain', 'bridge_upper95'): m[k]['measured_J'] = [0.0]
json.dump(m, open('results/metrics.json', 'w'), indent=1)
def point_stats():
    Mp_ = metric_M(False, None); g = gains(False, TS0, Mp_)
    gp = g['pooled'][0][0] - g['pooled'][1][0]
    mg = []
    for m_ in (0, 1):
        gm = gains(False, TS0, metric_M(False, m_)); mg.append(gm['pooled'][0][0] - gm['pooled'][1][0])
    t = lambda k: g[k][0][0] - g[k][1][0]
    return dict(pooled_concordance_gain=gp, minimum_target_or_map_gain=min([t('b5.155'), t('b5.762')] + mg), bridge_gain=float(np.mean([t(f'task:{x}') for x in BRIDGE])))
full = point_stats(); jk = {k: [] for k in full}
for i_ in range(NB):
    BW = np.ones(NB); BW[i_] = 0; ps_ = point_stats()
    for k in full: jk[k].append(ps_[k])
BW = np.ones(NB)
units = {}
for k in full:   # centered jackknife pseudo-values: mean equals the full-sample statistic exactly
    pv = NB * full[k] - (NB - 1) * np.array(jk[k]); units[k] = pv - pv.mean() + full[k]
for k, ref in (('pooled_lower95', 'pooled_concordance_gain'), ('pooled_upper95', 'pooled_concordance_gain'), ('bridge_upper95', 'bridge_gain')):
    units[k] = units[ref] - full[ref] + metrics[k]
units['fp16_reversal_detected'] = np.full(NB, metrics['fp16_reversal_detected'])
with open('results/per_unit.jsonl', 'w') as f:
    for k, v in metrics.items():
        for b_ in range(NB): f.write(json.dumps(dict(metric=k, group='passage_order', unit=f'bundle-{b_}', value=float(units[k][b_]))) + '\n')
        if k != 'fp16_reversal_detected':
            for b_ in range(NB): f.write(json.dumps(dict(metric=k, group='measured_J', unit=f'bundle-{b_}', value=0.0)) + '\n')
json.dump({k: {'full': float(full[k]), 'jackknife_loo': [float(x) for x in jk[k]]} for k in full}, open('results/jackknife.json', 'w'))
print(json.dumps(metrics, indent=1)); print('conc', {k: v for k, v in conc0.items() if not k.startswith('task')}); print('target comps', res['target_min_components'], 'mapg', mapg0)
print('bridge tasks', {t: gain0[f'task:{t}'] for t in BRIDGE}); print('ties', tiesM, tiesJ, 'short conc', cs, 'discordant', len(disc))
print('rev detected', [r['config'] for r in rev if r.get('detected')])
# figure
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
os.makedirs('results/figures', exist_ok=True)
fig, ax = plt.subplots(figsize=(6, 3.6)); ks = [f'b{b}' for b in budgets] + ['pooled']; x = np.arange(len(ks))
ax.bar(x - .2, [conc0[k][1] for k in ks], .4, label='measured J'); ax.bar(x + .2, [conc0[k][0] for k in ks], .4, label='passage-order M (long)')
ax.axhline(.5, c='gray', lw=.8, ls=':'); ax.set_xticks(x); ax.set_xticklabels([k.replace('b', '') + ' GB' if k != 'pooled' else 'pooled' for k in ks]); ax.set_ylabel('concordance with verdict macro'); ax.set_ylim(0, 1); ax.legend(fontsize=8)
ax.set_title('Qwen3-8B, 25 configs, 69 within-budget pairs, 128 bundles', fontsize=8); fig.tight_layout(); fig.savefig('results/figures/concordance.png', dpi=110)
open('results/figures.yaml', 'w').write("""- file: figures/concordance.png
  title: Concordance with the verdict macro, passage-order M vs measured J
  caption: Point estimates on the fixed 25-configuration panel; one panel, seed 95; pairs are within budget (10, 28, 10, 21 pairs at 4.548, 5.155, 5.357, 5.762 GB).
  how_to_read: Higher bar = ranks configurations in the same order as the archived verdict macro; 0.5 is chance.
  claim: C-0121
""")
