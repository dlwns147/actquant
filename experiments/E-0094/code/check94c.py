"""E-0094 exec_3: the exactness check of decision Q-034 option A (deviation): per trace and component, m = 4,096 targets,
   q_offset = mean_t (log p_q_sim - log p_q_dec)  (scorer quantized log-probs vs production decode quantized log-probs),
   pass iff |q_offset| <= 0.001 nats/token for every (trace, component) of 8 traces x 6 components; the scorer's fp16 path vs itself = 0.
Same code as check94b (sim94b vs fake93k3 / engine93x decode, same 6 components) on 4 NEW traces given by --idx; the 4 exec_2 traces
(38, 30, 23, 19; results/smoke/check_b/diag.json, q_offset there = fp_offset - gap = the same quantity) are pooled via --pool.
The registered-gap fields of check94b are kept for reference.
  python check94c.py --traces <calib>/traces.jsonl --out <dir> --idx 29,44,21,18 --pool <check_b>/diag.json [--M 4096]
--- check94b docstring follows ---
E-0094 exec_2: the registered scorer exactness check on the engine93sp3 fake rule (sim94b vs fake93k3 decode).
Per trace and component, m target tokens g_0..g_{m-1}:
   dNLL_parallel = mean_t [log p_fp16_sim - log p_q_sim]          (sim94b, one parallel forward each, bf16)
   dNLL_decode   = sum_t (log p_fp16_dec - log p_q_dec) / m       (production decode logits, tokens forced to the trace)
   pass iff |dNLL_parallel - dNLL_decode| <= 0.001 nats/token for every (trace, component); fp16 sim vs itself = 0 exactly.
Decode reference:
 - W components and their fp16 baseline: engine93x mode 'fp' (as exec_1).
 - K / V components and their fp16 baseline: fake93k3.Engine (the fake path of engine93sp3: rule (a), deferred masks) with the
   quantize-dequantize calls (_fk / _fv) restricted to the one (layer, part); every other layer / part is stored raw, and its masks
   are all ones (the arch prunes only the selected part). Baseline = the same engine with no part selected.
 - the 4 traces run together at B = 4 (equal forced lengths; dense ops at the fixed MF row count, per-row attention).
Traces: 2 with prompt n > 128 (masks at prefill) and 2 with n < 128 (masks deferred to token 128); each with >= M generated
tokens. The criterion is evaluated at m = M; prefixes 400 / 1024 / 2048 are reported too. Per-token arrays -> check_tokens.npz.
  python check94b.py --traces <calib>/traces.jsonl --out <dir> [--M 4096]        (cwd = search_tf5, env E-0093 code/env.sh)"""
import argparse, json, os, sys, time
sys.path.insert(0, os.getcwd())
import numpy as np, torch
import engine85 as E85, engine93x as X, fake93k3 as FK3
from sim94b import Sim, R
ap = argparse.ArgumentParser(); ap.add_argument('--traces', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--M', type=int, default=4096); ap.add_argument('--idx', required=True); ap.add_argument('--pool', default='')
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
TR = [json.loads(l) for l in open(a.traces)]; L = 36; M = a.M; PREF = sorted({P for P in (400, 1024, 2048) if P < M} | {M})
ev, cfg = E85.build_ev(); LIN = cfg['linear']


def arch(w=None, kv=None):
    A = dict(q=dict(w={l: [16] * L for l in LIN}, k=[[2, 128]] * L, v=[[2, 128]] * L), p=dict(k=[0] * L, v=[0] * L))
    if w: A['q']['w'][w[1]] = [w[2] if i == w[0] else 16 for i in range(L)]
    if kv:
        l, part, b, g, p = kv; A['q'][part] = [[b, g] if i == l else [2, 128] for i in range(L)]; A['p'][part] = [p if i == l else 0 for i in range(L)]
    return A


model = ev.sample(arch())
import model.KIVICache as KC
sim = Sim(model, KC)


class Ref(FK3.Engine):
    """fake93k3 with quantization only on (layer, part) = sel (None: nothing quantized)."""
    def __init__(s, model, sel):
        super().__init__(model); s.sel = sel

    def _fk(s, l, r, x): return FK3.Engine._fk(s, l, r, x) if s.sel == (l, 'k') else x
    def _fv(s, l, r, x): return FK3.Engine._fv(s, l, r, x) if s.sel == (l, 'v') else x


def decode_lp(eng, tests):
    lp = {t['idx']: [] for t in tests}
    def hook(act, lg, prefill=False):
        for i, st in enumerate(act):
            g = st['gen']; f = st['it']['force']
            if len(g) < len(f): lp[st['it']['idx']].append(float(torch.log_softmax(lg[i].float(), -1)[f[len(g)]]))
    eng.on_step = hook; eng.alloc(len(tests), max(len(t['prompt_ids']) for t in tests) + M + 16)
    items = [dict(idx=t['idx'], ids=t['prompt_ids'], cap=M, force=t['gen_ids'][:M]) for t in tests]
    eng.run(items, M, True, 94, lambda it, r: None, stops=(), log=lambda m: None)
    dl = getattr(eng, 'dec_log', None); eng.free()
    for k in lp: assert len(lp[k]) == M, (k, len(lp[k]))
    return {k: np.array(v) for k, v in lp.items()}, (list(dl) if dl is not None else None)


@torch.no_grad()
def sim_lp(t, comp):
    pr, ge = t['prompt_ids'], t['gen_ids'][:M]; ids = torch.tensor(pr + ge, device='cuda'); n = len(pr); x, cs = sim.embed(ids)
    if comp is None or comp[0] == 'w': return sim.run_from(0, x, cs, ids, n).double().cpu().numpy(), {}
    _, l, part, b, g, p = comp
    for i in range(l): x = sim.layer_fp(i, x, cs)
    q, k, v = sim.qkv(l, x, cs); Mk = sim.mask(sim.mask_src(pr + ge, n), l, part, p)
    first = sim.kv_first(l, cs, (q, k, v), Mk, n, part, b, g)
    return sim.run_from(l, x, cs, ids, n, first).double().cpu().numpy(), dict(pruned_ch=int((Mk == 0).sum()))


COMPS = [('w', 9, 'mlp.down_proj', 2), ('w', 30, 'self_attn.q_proj', 3),
         ('kv', 4, 'k', 2, 32, 32), ('kv', 22, 'k', 3, 128, 16), ('kv', 13, 'v', 2, 64, 48), ('kv', 33, 'v', 4, 128, 16)]
BYI = {t['idx']: t for t in TR}; tests = [BYI[int(i)] for i in a.idx.split(',')]
assert all(t['n_tokens'] >= M for t in tests)
res = dict(M=M, traces=[dict(idx=t['idx'], n=len(t['prompt_ids']), m=M) for t in tests], rows=[])
TOK = {}
def save():
    json.dump(res, open(f'{a.out}/check.json', 'w'), indent=1); np.savez_compressed(f'{a.out}/check_tokens.npz', **TOK)
t00 = time.time()
dX, _ = decode_lp(X.Engine(model, mode='fp'), tests)
dF, dlog = decode_lp(Ref(model, None), tests)
SF = {}
for t in tests:
    i = t['idx']; s1, _ = sim_lp(t, None); s2, _ = sim_lp(t, None); SF[i] = s1
    TOK[f'fp_sim_{i}'] = s1; TOK[f'fp_decX_{i}'] = dX[i]; TOK[f'fp_decF_{i}'] = dF[i]
    res['rows'].append(dict(idx=i, comp='fp16', dnll_parallel_self=float(np.mean(s1 - s2)), bitwise_equal=bool((s1 == s2).all()),
                            sim_vs_decX_max_abs=float(np.abs(s1 - dX[i]).max()), sim_vs_decX_mean=float(np.mean(s1 - dX[i])),
                            decF_vs_decX_max_abs=float(np.abs(dF[i] - dX[i]).max()),
                            calib_lp_vs_decX_max_abs=float(np.abs(np.array(t['lp'][:M]) - dX[i]).max())))
    print('[check]', json.dumps(res['rows'][-1]), flush=True)
save()
for c in COMPS:
    if c[0] == 'w':
        _, l, lin, b = c; ev.sample(arch(w=(l, lin, b))); name = f'W L{l} {lin} w{b}'; dq, dl = decode_lp(X.Engine(model, mode='fp'), tests); base = dX
    else:
        _, l, part, b, g, p = c; ev.sample(arch(kv=(l, part, b, g, p))); name = f'{part.upper()} L{l} b{b} g{g} p{p}'
        dq, dl = decode_lp(Ref(model, (l, part)), tests); base = dF
    for t in tests:
        i = t['idx']; n = len(t['prompt_ids']); sq, info = sim_lp(t, c); sfp = SF[i]
        gs = (sfp - sq) - (base[i] - dq[i]); TOK[f'gap_{name}_{i}'] = gs
        pos = n - 1 + np.arange(M)
        if c[0] == 'w': reads = np.ones(M, bool)
        else: thr = (pos // R) * R if c[2] == 'k' else np.maximum(pos - R, 0); reads = (pos >= n) & (thr > 0)
        r = dict(idx=i, n=n, m=M, comp=name, deferred_rows=dl, **info)
        qd = sq - dq[i]; TOK[f'qoff_{name}_{i}'] = qd
        r['q_offset'] = {f'm{P}': float(qd[:P].mean()) for P in PREF}; r['fp_offset'] = float((sfp - base[i]).mean())
        r['q_pass'] = abs(r['q_offset'][f'm{M}']) <= 1e-3
        for P in PREF:
            dp = float(np.mean((sfp - sq)[:P])); dd = float(np.sum((base[i] - dq[i])[:P]) / P)
            r[f'm{P}'] = dict(dnll_parallel=dp, dnll_decode=dd, abs_diff=abs(dp - dd))
        r.update(dnll_parallel=r[f'm{M}']['dnll_parallel'], dnll_decode=r[f'm{M}']['dnll_decode'], abs_diff=r[f'm{M}']['abs_diff'], pass_=r[f'm{M}']['abs_diff'] <= 1e-3,
                 gap_signed_mean_noread=float(gs[~reads].mean()) if (~reads).any() else None, gap_signed_mean_read=float(gs[reads].mean()) if reads.any() else None,
                 gap_sd=float(gs.std()), per_token_gap_max=float(np.abs(gs).max()), per_token_gap_mean=float(np.abs(gs).mean()))
        res['rows'].append(r); print('[check]', json.dumps(r), flush=True)
    save(); ev.sample(arch())
rows = [r for r in res['rows'] if r['comp'] != 'fp16']
res['summary'] = dict(n=len(rows), n_pass=sum(r['pass_'] for r in rows), max_abs_diff=max(r['abs_diff'] for r in rows),
                      by_prefix={P: dict(n_pass=sum(r[f'm{P}']['abs_diff'] <= 1e-3 for r in rows), max_abs_diff=max(r[f'm{P}']['abs_diff'] for r in rows)) for P in PREF},
                      fp16_exact_zero=all(r['bitwise_equal'] and r['dnll_parallel_self'] == 0 for r in res['rows'] if r['comp'] == 'fp16'),
                      wall_s=time.time() - t00)
res['summary']['registered_gap_PASS'] = all(r['pass_'] for r in rows)
Q = [dict(idx=r['idx'], n=r['n'], comp=r['comp'], q_offset=r['q_offset'][f'm{M}'], src='exec_3') for r in rows]
if a.pool:
    Q += [dict(idx=r['idx'], n=r['n'], comp=r['comp'], q_offset=r['m4096']['q_offset'], src='exec_2') for r in json.load(open(a.pool))]
res['q_rows'] = Q
res['summary'].update(q_n=len(Q), q_n_pass=sum(abs(q['q_offset']) <= 1e-3 for q in Q), q_max_abs=max(abs(q['q_offset']) for q in Q),
                      q_traces=sorted({q['idx'] for q in Q}), q_traces_short_prompt=sorted({q['idx'] for q in Q if q['n'] < R}))
res['summary']['PASS'] = (res['summary']['q_n_pass'] == len(Q) == 48 and res['summary']['fp16_exact_zero'] and len(res['summary']['q_traces_short_prompt']) >= 3)
print('[check] SUMMARY', json.dumps(res['summary']), flush=True); save()
