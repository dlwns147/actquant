"""E-0094 step 2 sanity (prereg 'Sanity', scorer exactness) + scorer timing.
Exactness: 4 fixed short traces = the 4 calibration traces with the longest prompts (all n > 128, so ThinK masks exist and the
prefill-quantized region is non-empty), each cut to its first M = 400 generated tokens (crosses >= 3 K-group boundaries and the
V residual boundary). 6 components (2 W, 2 K, 2 V; groups 32 / 64 / 128, pruning 0-48, sink fk = 128 case). Per trace and
component, with the m = M target tokens g_0..g_{M-1}:
   dNLL_parallel = mean_t [log p_fp16_sim - log p_q_sim]      (sim94: one parallel forward each)
   dNLL_decode   = sum_t (log p_fp16_dec - log p_q_dec) / m   (production decode logits, B = 1, tokens forced to the trace)
   pass iff |dNLL_parallel - dNLL_decode| <= 0.001 nats/token for every (trace, component); fp16 path: sim fp16 vs itself = 0 exactly.
Production decode: engine93x mode 'fp' (fp16 and W components; the W model = AWQ table build of that arch) and mode 'fake' (the
engine85 rule that engine93s / engine93sp reproduce bitwise-batch-invariantly, E-0093 steps 6-10) restricted to the one quantized
(layer, part): the prompt is prefilled by the production KIVI fake cache (masks, prefill quantization), every other layer / part
is replaced by the raw prefill K / V with all-ones masks, and decode-time fake_quant calls of other (layer, part) are identity.
(engine93sp's packed widths 2 / 3 / 4 / 8 cannot hold FP16 layers, so a one-component config cannot run on it.)
Timing: per-option sim time on 3 full-length traces (short / median / long) at layers 0 / 18 / 35 for W / K / V, and the W build
(component switch) time; written for the budget gate.
  python check94.py --traces <calib dir>/traces.jsonl --out <dir>        (cwd = search_tf5, env E-0093 code/env.sh)"""
import argparse, json, os, sys, time
sys.path.insert(0, os.getcwd())
import numpy as np, torch
import engine85 as E85, engine93x as X
from sim94 import Sim
ap = argparse.ArgumentParser(); ap.add_argument('--traces', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--M', type=int, default=400); ap.add_argument('--skip_time', type=int, default=0); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
TR = [json.loads(l) for l in open(a.traces)]; L = 36
ev, cfg = E85.build_ev(); LIN = cfg['linear']
def arch(w=None, kv=None):
    """w = (layer, linear, bits) or None; kv = (layer, part, bits, group, prune) or None. Other parts: W 16, KV (2, 128) unpruned
    (overwritten raw in the fake reference; unused in fp)."""
    A = dict(q=dict(w={l: [16] * L for l in LIN}, k=[[2, 128]] * L, v=[[2, 128]] * L), p=dict(k=[0] * L, v=[0] * L))
    if w: A['q']['w'][w[1]] = [w[2] if i == w[0] else 16 for i in range(L)]
    if kv:
        l, part, b, g, p = kv; A['q'][part] = [[b, g] if i == l else [2, 128] for i in range(L)]; A['p'][part] = [p if i == l else 0 for i in range(L)]
    return A
model = ev.sample(arch()); kc = model.config.kivi_config
import model.KIVICache as KC
sim = Sim(model, KC, KC.fake_quant)
print('[check] fake_quant', KC.fake_quant.__name__, 'think', kc.enable_think, flush=True)


class _Track(list):
    def __init__(s, xs, eng): super().__init__(xs); s.eng = eng
    def __iter__(s):
        for i, x in enumerate(list.__iter__(s)):
            s.eng._cur = i; yield x
        s.eng._cur = None


class RefFake(X.Engine):
    """engine93x fake decode with only (layer sel[0], part sel[1]) quantized."""
    def __init__(s, model, sel):
        super().__init__(model, mode='fake'); s.sel = sel; s._cur = None; s.layers = _Track(model.model.layers, s); real = s.KC; eng = s
        class P:
            def __getattr__(self, k): return getattr(real, k)
            @staticmethod
            def fake_quant(x, g, b, along='channel', *r):
                return real.fake_quant(x, g, b, along, *r) if (eng._cur, 'k' if along == 'channel' else 'v') == eng.sel else x
        s.KC = P()

    @torch.no_grad()
    def prefill(s, ids, r):
        X.Engine.prefill(s, ids, r)                                   # production fake prefill (all layers per kc)
        kc = s.kc; keep = (kc.residual_length, kc.enable_think); kc.residual_length = 10 ** 9; kc.enable_think = False
        try:
            c = s.CV.make_kivi_cache(s.m.config); lg = s.m(torch.tensor([ids], device='cuda'), cache=c, use_cache=True, logits_to_keep=1).logits[:, -1]
        finally:
            kc.residual_length, kc.enable_think = keep
        cat = lambda x, y: x if y is None else (y if x is None else torch.cat([x, y], 2)); n = len(ids); l0, part = s.sel
        for l in range(s.nl):
            k = cat(c.key_states_quant_trans_cache[l], c.key_states_full_cache[l]); v = cat(c.value_states_quant_cache[l], c.value_states_full_cache[l])
            if not (l == l0 and part == 'k'): s.K[l][r, :, :n] = k[0]; s.km[l, r] = 1
            if not (l == l0 and part == 'v'): s.V[l][r, :, :n] = v[0]; s.vm[l, r] = 1
        return lg[0].float()


def decode_lp(eng, prompt, force):
    lp = []
    def hook(act, lg, prefill=False):
        st = act[0]; t = st['it']['force'][len(st['gen'])]; lp.append(float(torch.log_softmax(lg[0].float(), -1)[t]))
    eng.on_step = hook; eng.alloc(1, len(prompt) + len(force) + 16)
    eng.run([dict(idx=0, ids=prompt, cap=len(force), force=force)], len(force), True, 94, lambda it, r: None, stops=(), log=lambda m: None); eng.free()
    assert len(lp) == len(force); return np.array(lp)


@torch.no_grad()
def sim_lp(prompt, gen, comp):
    ids = torch.tensor(prompt + gen, device='cuda'); n = len(prompt); x, cs = sim.embed(ids)
    if comp is None or comp[0] == 'w': return sim.run_from(0, x, cs, ids, n).double().cpu().numpy()
    _, l, part, b, g, p = comp
    for i in range(l): x = sim.layer_fp(i, x, cs)
    q, k, v = sim.qkv(l, x, cs); msk = sim.masks(q, k, v, n, p if part == 'k' else 0, p if part == 'v' else 0)
    first = sim.kv_first(l, cs, (q, k, v), msk, n, part, b, g, True)
    r = sim.run_from(l, x, cs, ids, n, first).double().cpu().numpy()
    return r, dict(k_pruned=int((msk[0] == 0).sum()), v_pruned=int((msk[1] == 0).sum()))


COMPS = [('w', 9, 'mlp.down_proj', 2), ('w', 30, 'self_attn.q_proj', 3),
         ('kv', 4, 'k', 2, 32, 32), ('kv', 22, 'k', 3, 128, 0), ('kv', 13, 'v', 2, 64, 48), ('kv', 33, 'v', 4, 128, 16)]
tests = sorted(TR, key=lambda d: -len(d['prompt_ids']))[:4]
res = dict(M=a.M, traces=[dict(idx=t['idx'], n=len(t['prompt_ids']), m=min(a.M, t['n_tokens'])) for t in tests], rows=[])
def save(): json.dump(res, open(f'{a.out}/check.json', 'w'), indent=1)
t00 = time.time()
# fp16: decode reference + sim (twice: exact-zero check)
FP = {}
for t in tests:
    pr, ge = t['prompt_ids'], t['gen_ids'][:a.M]
    dec = decode_lp(X.Engine(model, mode='fp'), pr, ge); s1 = sim_lp(pr, ge, None); s2 = sim_lp(pr, ge, None)
    FP[t['idx']] = (dec, s1)
    res['rows'].append(dict(idx=t['idx'], comp='fp16', dnll_parallel_self=float(np.mean(s1 - s2)), bitwise_equal=bool((s1 == s2).all()),
                            sim_vs_decode_fp_max_abs=float(np.abs(s1 - dec).max()), sim_vs_decode_fp_mean=float(np.mean(s1 - dec)),
                            calib_lp_vs_decode_max_abs=float(np.abs(np.array(t['lp'][:len(ge)]) - dec).max())))
    print('[check]', json.dumps(res['rows'][-1]), flush=True)
save()
for c in COMPS:
    if c[0] == 'w':
        _, l, lin, b = c; ev.sample(arch(w=(l, lin, b))); name = f'W L{l} {lin} w{b}'
    else:
        _, l, part, b, g, p = c; ev.sample(arch(kv=(l, part, b, g, p))); name = f'{part.upper()} L{l} b{b} g{g} p{p}'
    for t in tests:
        pr, ge = t['prompt_ids'], t['gen_ids'][:a.M]; dfp, sfp = FP[t['idx']]
        if c[0] == 'w': dq = decode_lp(X.Engine(model, mode='fp'), pr, ge); sq = sim_lp(pr, ge, c); info = {}
        else: dq = decode_lp(RefFake(model, (l, part)), pr, ge); sq, info = sim_lp(pr, ge, c)
        dp = float(np.mean(sfp - sq)); dd = float(np.sum(dfp - dq) / len(ge))
        tok_gap = np.abs((sfp - sq) - (dfp - dq))
        r = dict(idx=t['idx'], n=len(pr), m=len(ge), comp=name, dnll_parallel=dp, dnll_decode=dd, abs_diff=abs(dp - dd), pass_=abs(dp - dd) <= 1e-3,
                 per_token_gap_max=float(tok_gap.max()), per_token_gap_mean=float(tok_gap.mean()), **info)
        res['rows'].append(r); print('[check]', json.dumps(r), flush=True); save()
    ev.sample(arch())
rows = [r for r in res['rows'] if r['comp'] != 'fp16']
res['summary'] = dict(n=len(rows), n_pass=sum(r['pass_'] for r in rows), max_abs_diff=max(r['abs_diff'] for r in rows),
                      fp16_exact_zero=all(r['bitwise_equal'] and r['dnll_parallel_self'] == 0 for r in res['rows'] if r['comp'] == 'fp16'),
                      PASS=all(r['pass_'] for r in rows) and all(r['bitwise_equal'] for r in res['rows'] if r['comp'] == 'fp16'), wall_s=time.time() - t00)
print('[check] SUMMARY', json.dumps(res['summary']), flush=True); save()

if not a.skip_time:
    srt = sorted(TR, key=lambda d: d['n_tokens']); pick = [srt[0], srt[len(srt) // 2], srt[-1]]; tm = []
    def tsync(f):
        torch.cuda.synchronize(); t0 = time.time(); f(); torch.cuda.synchronize(); return time.time() - t0
    for t in pick:
        pr, ge = t['prompt_ids'], t['gen_ids']; T = len(pr) + len(ge)
        tm.append(dict(idx=t['idx'], T=T, part='fp_full', layer=0, sec=tsync(lambda: sim_lp(pr, ge, None))))
        for l in (0, 18, 35):
            for c in (('kv', l, 'k', 2, 32, 32), ('kv', l, 'v', 2, 64, 48)):
                tm.append(dict(idx=t['idx'], T=T, part=c[2], layer=l, sec=tsync(lambda: sim_lp(pr, ge, c))))
            ids = torch.tensor(pr + ge, device='cuda'); x, cs = sim.embed(ids)
            with torch.no_grad():
                for i in range(l): x = sim.layer_fp(i, x, cs)
                tm.append(dict(idx=t['idx'], T=T, part='w_from_layer', layer=l, sec=tsync(lambda: sim.run_from(l, x, cs, ids, len(pr)))))
                q, k, v = sim.qkv(l, x, cs); msk = sim.masks(q, k, v, len(pr), 32, 48)
                f1 = sim.kv_first(l, cs, (q, k, v), msk, len(pr), 'k', 2, 32, True)
                tm.append(dict(idx=t['idx'], T=T, part='k_from_layer', layer=l, sec=tsync(lambda: sim.run_from(l, x, cs, ids, len(pr), f1))))
                f2 = sim.kv_first(l, cs, (q, k, v), msk, len(pr), 'v', 2, 64, True)
                tm.append(dict(idx=t['idx'], T=T, part='v_from_layer', layer=l, sec=tsync(lambda: sim.run_from(l, x, cs, ids, len(pr), f2))))
            print('[time]', json.dumps(tm[-5:]), flush=True)
    sw = [tsync(lambda: ev.sample(arch(w=(l, 'mlp.up_proj', 2)))) for l in (3, 20)]; ev.sample(arch())
    res['timing'] = dict(rows=tm, w_build_s=sw, peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30); save()
    print('[time] w_build', sw, 'peak', res['timing']['peak_gib'], flush=True)
print(f'[check] done {time.time() - t00:.0f}s', flush=True)
