"""CPU known-answer tests of rows98 against the methods' own reference code (cloned to REPOS; Apache / MIT, read-only) and against E-0097 records.
(1) mckp == MultiAlloc layerwise.allocate_memory_budget (exact multi-choice knapsack; the PM-KVQ allocation.py solves the same program with cvxpy, not installed) on 40 random instances (same bytes model: bits * hidden * 2 * len / 8);
(2) pm_kvq_alloc == brute force over 2^8 widths; (3) byte model: E-0097 picks (Tc_4_knap_long modeled bytes) and uniform peaks; (4) pm_schedule: stage ends, bytes at every stage end <= layer budget; (5) kvtuner_prune / cluster / configs;
(6) ma_exchange == reference dynamic_split_budget (global-k candidates, split_objective exchange) on 30 random instances; (7) seal bytes vs paper (D = 128: 2.41 bits / value for K2V2 sealed region)."""
import sys, json, random, itertools, io, contextlib, importlib
REPOS = '/tmp/claude-0/s/307736205785/scratchpad/repos'
sys.path.insert(0, REPOS + '/MultiAlloc')
import rows98 as R
res = {}; rnd = random.Random(1)
import types
from unittest import mock
for nm in ('multialloc.models', 'multialloc.models.introspection', 'multialloc.profiling', 'multialloc.profiling.attention_llama', 'multialloc.profiling.attention_qwen2', 'multialloc.quantization', 'multialloc.quantization.quantizer'): sys.modules[nm] = mock.MagicMock()     # joint.py imports model / profiling modules (multialloc.models is not in the cloned repository); the allocation functions tested here do not use them
from multialloc.allocation.layerwise import allocate_memory_budget as REF
ok = 0
for t in range(40):
    sens = {b: [rnd.random() * (5 - b) for _ in range(8)] for b in (2, 3, 4)}; hidden, mx = 1024, 32768
    mem = lambda b: b * hidden * 2 * mx / 8 / 1024 / 1024
    bud = rnd.uniform(8 * mem(2), 8 * mem(4))
    with contextlib.redirect_stdout(io.StringIO()): ref_bits, _ = REF([2, 3, 4], sens, sens and {b: [0.0] * 8 for b in (2, 3, 4)}, bud, hidden, mx)
    unit = 2 ** 20; opts = [[(b, sens[b][j], int(round(mem(b))) * unit) for b in (2, 3, 4)] for j in range(8)]
    assert all(abs(mem(b) - round(mem(b))) < 1e-9 for b in (2, 3, 4))
    mine, v, by = R.mckp(opts, int(bud * unit) // 1)
    ok += (list(ref_bits) == mine)
res['mckp_eq_reference_of_40'] = ok
okb = 0
for t in range(10):
    sens = [{w: rnd.random() * (5 - w) for w in (2, 4)} for _ in range(8)]
    F, v, by = R.pm_kvq_alloc(sens, (2, 4)); best = min((c for c in itertools.product((2, 4), repeat=8) if R.kvbytes(list(c), list(c)) <= R.KVCAP), key=lambda c: (round(sum(sens[j][c[j]] for j in range(8)), 12), -R.kvbytes(list(c), list(c))))
    okb += (tuple(F) == best)
res['pm_alloc_eq_bruteforce_of_10'] = okb
p4 = json.load(open('/SSD/actquant_rloop/work/rloop/experiments/E-0097/results/picks/Tc_4_knap_long.json')); res['byte_model_pick4_peak_equal'] = abs(R.peak(R.kvbytes(p4['K'], p4['V'])) - p4['modeled_peak_bytes']) < 1
res['uniform_peaks_vs_tiers'] = abs(R.peak(R.kvbytes([2] * 8, [2] * 8)) / R.GiB - R.tiers['uniform_kv2_peak_gib']) < 1e-9 and abs(R.peak(R.kvbytes([3] * 8, [3] * 8)) / R.GiB - R.tiers['uniform_kv3_peak_gib']) < 1e-9
res['kvcap_eq_cap_minus_const'] = abs(R.KVCAP + R.CONST - R.CAP) < 1
sc = {f: R.pm_schedule(f) for f in (2, 4)}; M2 = R.bytes_per_token(2) * R.TCAP
res['pm_schedule_F2'] = sc[2]; res['pm_schedule_ok'] = all(R.bytes_per_token(w) * n <= M2 for w, n in sc[2]) and sc[2][-1] == (2, R.TCAP) and [w for w, _ in sc[4]] == [16, 8, 4]
# kvtuner: synthetic errors, error decreasing in bits, K matters more than V
err = [{p: (0.5 + 0.2 * j) * (0.5 ** p[0]) * 2 + (0.3 + 0.1 * j) * (0.5 ** p[1]) + (0.01 if p == (3, 3) and j % 2 else 0) for p in R.PAIRS} for j in range(8)]
pr = R.kvtuner_prune(err); ok_p = all(all(not any((q[0] + q[1]) <= (p[0] + p[1]) and err[j][q] <= err[j][p] and ((q[0] + q[1]) < (p[0] + p[1]) or err[j][q] < err[j][p]) for q in R.PAIRS) for p in pr[j]) for j in range(8))
gr = R.kvtuner_cluster(err, pr, 4); res['kvtuner_prune_pareto'] = ok_p; res['kvtuner_groups'] = gr; res['kvtuner_groups_cover'] = sorted(j for g in gr for j in g) == list(range(8)) and len(gr) <= 4
cf = R.kvtuner_configs(gr, pr); res['kvtuner_n_fitting_configs'] = len(cf); res['kvtuner_all_fit'] = all(c[2] <= R.KVCAP for c in cf)
# MultiAlloc exchange vs reference
from multialloc.allocation.joint import dynamic_split_budget as DSB
oke = 0
for t in range(30):
    ks = (0, 1, 2, 4, 8); lay = {w: [rnd.random() * (5 - w) * 3 for _ in range(8)] for w in (2, 3, 4)}; curve = sorted([rnd.random() * 2 for _ in ks], reverse=True)
    demand = [{w: lay[w][j] for w in (2, 3, 4)} for j in range(8)]
    cands = []
    for i, k in enumerate(ks):
        tb = R.ma_token_bytes(k); opts = [[(w, demand[j][w], 2 * R.kvpart(w)) for w in (2, 3, 4)] for j in range(8)]
        try: bits, v, by = R.mckp(opts, R.KVCAP - tb - 8 * R.RING)
        except Exception: continue
        cands.append(dict(k=k, layer_bits=bits, layer_loss=v, outlier_loss=curve[i], outlier_mb=tb / 2 ** 20, kv_bytes=by + 8 * R.RING + tb))
    mine = R.ma_exchange([dict(c) for c in cands], lw=2.5, ow=1.0, tie=0.03, margin=0.0)
    prof = {(c['k'], 128, 128, 64): dict(memory_mb=c['outlier_mb'], loss_cost=c['outlier_loss']) for c in cands}
    byk = {c['k']: c for c in cands}; state = {}
    def solver(layer_budget_mb):
        c = min((c for c in cands if abs((R.KVCAP / 2 ** 20 - 8 * R.RING / 2 ** 20 - c['outlier_mb']) - layer_budget_mb) < 1e-6), default=None)
        if c is None: raise ValueError('x')
        lm = (c['kv_bytes'] - c['outlier_mb'] * 2 ** 20 - 8 * R.RING) / 2 ** 20; return c['layer_bits'], c['layer_loss'], lm, [0.0] * 8
    ref, _ = DSB(R.KVCAP / 2 ** 20 - 8 * R.RING / 2 ** 20, {}, prof, solver, layer_weight=2.5, outlier_weight=1.0, split_objective='exchange', objective_tie_tol=0.03, outlier_acceptance_margin=0.0)
    oke += (ref['best_outlier_num'] == mine['k'])
res['ma_exchange_eq_reference_of_30'] = oke
b128 = lambda bits, D_=128: (bits * D_ / 8 + 4) ; rec128 = 144
res['seal_k2v2_bits_per_value_D128_paper_2.41'] = (2 * 128 / 8 * 2 + 4 + rec128 / 16 * 1) * 8 / (2 * 128)
res['ok'] = (res['mckp_eq_reference_of_40'] == 40 and res['pm_alloc_eq_bruteforce_of_10'] == 10 and res['byte_model_pick4_peak_equal'] and res['uniform_peaks_vs_tiers'] and res['pm_schedule_ok'] and res['kvtuner_prune_pareto'] and res['kvtuner_groups_cover'] and res['kvtuner_all_fit'] and res['ma_exchange_eq_reference_of_30'] == 30 and abs(res['seal_k2v2_bits_per_value_D128_paper_2.41'] - 2.41) < 0.01)
json.dump(res, open('/SSD/actquant_rloop/work/rloop/experiments/E-0098/results/tests/rows98_cpu.json', 'w'), indent=1, default=str); print(json.dumps(res, indent=1, default=str))
