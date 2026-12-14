"""E-0128 p2 fast128: seconds-scale long-horizon JSD evaluator. ONE teacher-forced prefill pass per trace group (prompt + A0 trace as the prompt of one vLLM request)
instead of replaying the trace as ~1M decode steps. The quantization is emulated inside the prefill kernels:
 KV   : own Triton attention kernel with TWO K/V sources (bf16 and fake-quantized, KIVI g128, per kv head / K / V width of the plan, Hadamard-256 rotation as vllm111).
        Query at position p sees key group g (128 tokens) fake-quantized iff g <= p//128 - 2 (= vllm111 decode rule: group coded when position (g+2)*128 is reached,
        the newest ~2 groups stay bf16 = residual) or (p >= prompt_len and g < (prompt_len-1)//128 - 1) (= prompt groups coded at prompt end). Quant arithmetic = _fq_group_kv.
 state: GDN prefill wrapper. mode 'seg': the trace is cut into segments of C tokens (multiple of 64); vLLM's own chunk kernel runs a segment from the carried state,
        then the carried state of every compressed head is fake-quantized in place with fq125's GGA kernel (MODE 0: GGA, empty PW queue). C=64 = every fla chunk boundary.
        mode 'tok' (token-level, decode semantics = fq125 fused decode kernel, GGA + PW queue every token) is in tok128.py (speed measurement / last-W-tokens variant).
        mode 'off': vLLM's own chunk kernel, state stays fp32.
 score: JSD of the last 512 trace positions vs the A0 decode teacher (top-128 + rest, same formula as eval128 / p6), mean over positions then over traces.
 The model is loaded once; plans are swapped in place (width tables only). Jobs: <inbox>/<id>.json {id, W [8][4][2], state_bits [24][32]} (eval128 format) or --plans a.json,b.json.
usage: python fast128.py --traces p6/traces118p6.json --teacher-file p6/teacher_A0.pt --calib calib118.pt --plans plan.json,... --out cells [--C 64] [--sub idx.json] [--nwin 512]"""
import argparse, json, os, sys, time
T_PROC = time.time()
os.environ.setdefault('VLLM_ENABLE_V1_MULTIPROCESSING', '0'); os.environ.setdefault('VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE', '0')
p = argparse.ArgumentParser()
p.add_argument('--traces', required=True); p.add_argument('--teacher-file', required=True); p.add_argument('--calib', default='calib118.pt')
p.add_argument('--plans', default=''); p.add_argument('--inbox', default=''); p.add_argument('--out', required=True); p.add_argument('--sub', default='')
p.add_argument('--C', type=int, default=64); p.add_argument('--W', type=int, default=0, help='last W tokens of every trace at token level (decode semantics)'); p.add_argument('--state', default='seg', choices=['seg', 'off']); p.add_argument('--kv', default='q', choices=['q', 'nq', 'orig'])
p.add_argument('--nwin', type=int, default=512); p.add_argument('--K', type=int, default=128); p.add_argument('--gt', type=int, default=65536, help='tokens per prefill step')
p.add_argument('--util', type=float, default=0.6); p.add_argument('--repeat', type=int, default=1); p.add_argument('--tag', default='f')
p.add_argument('--model', default='/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16'); p.add_argument('--items', default='items/pilot118.json')
p.add_argument('--seqs', type=int, default=0); p.add_argument('--serve', action='store_true', help='worker loop over --inbox (eval128 job format, claims/ + STOP), cells compatible with search128'); p.add_argument('--idle-exit', type=float, default=900); p.add_argument('--keep', action='store_true', help='save per-position jsd')
a = p.parse_args()
os.environ.setdefault('E111_LSTAR', '0')
import torch, triton, triton.language as tl
import numpy as np
import vllm111
import fq125, fq128loop
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt
from transformers import AutoTokenizer

dev = torch.device('cuda'); NW = a.nwin; K = a.K
CAL = torch.load(a.calib, map_location='cpu', weights_only=False); KEYS = sorted(CAL['w'])
ST = dict(kv=a.kv, state=a.state, C=a.C, Wtok=a.W, W=None, QM=None, E0=None, lens=None, live=False, res=None, stats=dict(attn=0, gdn_seg=0, gdn_orig=0))


# ============================================================================================== attention kernel (two K/V sources)
@triton.jit
def _fa(Q, Kb, Vb, Kq, Vq, O, T, E0, HI0, scale, NH: tl.constexpr, NKV: tl.constexpr, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, QUANT: tl.constexpr):
    pm = tl.program_id(0); h = tl.program_id(1); hk = h // (NH // NKV)
    m0 = pm * BM
    rows = m0 + tl.arange(0, BM); dd = tl.arange(0, D)
    qp = Q + rows[:, None].to(tl.int64) * (NH * D) + h * D + dd[None, :]
    q = tl.load(qp, mask=rows[:, None] < T, other=0.0)
    thr_r = rows // 128 - 2
    thr_r = tl.where(rows >= E0, tl.maximum(thr_r, HI0 - 1), thr_r)
    lastr = tl.minimum(m0 + BM - 1, T - 1)
    t_hi = lastr // 128 - 2
    t_hi = tl.where(lastr >= E0, tl.maximum(t_hi, HI0 - 1), t_hi)
    t_lo = m0 // 128 - 2
    t_lo = tl.where(m0 >= E0, tl.maximum(t_lo, HI0 - 1), t_lo)
    mi = tl.full([BM], -1e30, tl.float32); li = tl.zeros([BM], tl.float32); acc = tl.zeros([BM, D], tl.float32)
    hi_end = tl.minimum(m0 + BM, T)
    for n0 in range(0, hi_end, BN):
        cols = n0 + tl.arange(0, BN); kg = n0 // 128
        kmask = cols < T
        koff = cols[None, :].to(tl.int64) * (NKV * D) + hk * D + dd[:, None]
        voff = cols[:, None].to(tl.int64) * (NKV * D) + hk * D + dd[None, :]
        mode = 0
        if QUANT:
            if kg <= t_lo: mode = 1
            elif kg <= t_hi: mode = 2
        if mode == 0:
            kt = tl.load(Kb + koff, mask=kmask[None, :], other=0.0); s = tl.dot(q, kt)
        elif mode == 1:
            kt = tl.load(Kq + koff, mask=kmask[None, :], other=0.0); s = tl.dot(q, kt)
        else:
            kt = tl.load(Kb + koff, mask=kmask[None, :], other=0.0); kqt = tl.load(Kq + koff, mask=kmask[None, :], other=0.0)
            s = tl.where((kg <= thr_r)[:, None], tl.dot(q, kqt), tl.dot(q, kt))
        s = s * scale
        ok = (cols[None, :] <= rows[:, None]) & kmask[None, :]
        s = tl.where(ok, s, -1e30)
        mn = tl.maximum(mi, tl.max(s, 1)); al = tl.exp(mi - mn); pr = tl.exp(s - mn[:, None])
        li = li * al + tl.sum(pr, 1); acc = acc * al[:, None]
        prb = pr.to(tl.bfloat16)
        if mode == 0:
            vt = tl.load(Vb + voff, mask=kmask[:, None], other=0.0); acc += tl.dot(prb, vt)
        elif mode == 1:
            vt = tl.load(Vq + voff, mask=kmask[:, None], other=0.0); acc += tl.dot(prb, vt)
        else:
            vt = tl.load(Vb + voff, mask=kmask[:, None], other=0.0); vqt = tl.load(Vq + voff, mask=kmask[:, None], other=0.0)
            fl = (kg <= thr_r)[:, None]
            acc += tl.dot(tl.where(fl, prb, 0.0).to(tl.bfloat16), vqt) + tl.dot(tl.where(fl, 0.0, prb).to(tl.bfloat16), vt)
        mi = mn
    acc = acc / li[:, None]
    tl.store(O + rows[:, None].to(tl.int64) * (NH * D) + h * D + dd[None, :], acc.to(tl.bfloat16), mask=rows[:, None] < T)


def quant_kv(Kx, Vx, qk, qv):
    """Kx, Vx [T, nkv, D] bf16; qk, qv [nkv] fp32 (2^w - 1). KIVI g128 fake quant of every group (= vllm121._fq_group_kv arithmetic): K per channel over the 128 tokens,
    V per token per 128-channel chunk. fp32 IEEE div, round-half-even, no fma. Incomplete trailing group is never read as quantized."""
    T, nkv, D = Kx.shape; G = 128; Tp = (T + G - 1) // G * G
    k = torch.nn.functional.pad(Kx, (0, 0, 0, 0, 0, Tp - T)).float().view(Tp // G, G, nkv, D)
    mn = k.amin(1, keepdim=True); mx = k.amax(1, keepdim=True); q_ = qk.view(1, 1, nkv, 1)
    sc = torch.clamp_min((mx - mn) / q_, 1e-10)
    kq = torch.minimum(torch.clamp_min(torch.round((k - mn) / sc), 0.0), q_.expand_as(k)); kq = (kq * sc + mn).to(torch.bfloat16).view(Tp, nkv, D)[:T]
    v = torch.nn.functional.pad(Vx, (0, 0, 0, 0, 0, Tp - T)).float().view(Tp, nkv, D // G, G)
    vmn = v.amin(3, keepdim=True); vmx = v.amax(3, keepdim=True); q2 = qv.view(1, nkv, 1, 1)
    vs = torch.clamp_min((vmx - vmn) / q2, 1e-10)
    vq = torch.minimum(torch.clamp_min(torch.round((v - vmn) / vs), 0.0), q2.expand_as(v)); vq = (vq * vs + vmn).to(torch.bfloat16).view(Tp, nkv, D)[:T]
    return kq, vq


def attn_prefill(impl, layer, query, key, value, output, md, l):
    """whole-prompt causal attention for every sequence of the step (prefill only)."""
    D = impl.head_size; nh = impl.num_heads; nkv = impl.num_kv_heads
    lens = ST['lens']; assert md.query_start_loc.shape[0] - 1 == len(lens), (md.query_start_loc.shape, len(lens))
    quant = ST['kv'] == 'q'
    Hm = vllm111.hadamard(D, query.device) if quant else None
    off = 0
    out = output.view(-1, nh, D)
    for i, (L, P) in enumerate(lens):
        q = query[off:off + L].reshape(L, nh, D); k = key[off:off + L].reshape(L, nkv, D); v = value[off:off + L].reshape(L, nkv, D)
        if quant:
            dt = q.dtype
            q = (q.reshape(-1, D).float() @ Hm).to(dt).view(L, nh, D); k = (k.reshape(-1, D).float() @ Hm).to(dt).view(L, nkv, D); v = (v.reshape(-1, D).float() @ Hm).to(dt).view(L, nkv, D)
            kq, vq = quant_kv(k, v, ST['QM'][l, :, 0], ST['QM'][l, :, 1])
        else: kq, vq = k, v
        q = q.contiguous(); k = k.contiguous(); v = v.contiguous(); o = torch.empty_like(q)
        BM, BN = 64, 32
        _fa[(triton.cdiv(L, BM), nh)](q, k, v, kq.contiguous(), vq.contiguous(), o, L, P, (P - 1) // 128 - 1, float(impl.scale), NH=nh, NKV=nkv, D=D, BM=BM, BN=BN, QUANT=quant,
                                       num_warps=8, num_stages=1, enable_fp_fusion=False)
        if quant: o = (o.reshape(-1, D).float() @ Hm.t()).to(o.dtype).view(L, nh, D)
        out[off:off + L] = o; off += L
    ST['stats']['attn'] += 1
    return output


def patch_attention():
    from vllm.v1.attention.backends.triton_attn import TritonAttentionImpl as C
    of = C.forward

    def fwd(self, layer, query, key, value, kv_cache, attn_metadata, output=None, output_scale=None, output_block_scale=None, **kw):
        if not ST['live'] or ST['kv'] == 'orig' or attn_metadata is None:
            return of(self, layer, query, key, value, kv_cache, attn_metadata, output=output, output_scale=output_scale, output_block_scale=output_block_scale, **kw)
        l = getattr(self, '_f128l', None)
        if l is None: l = self._f128l = vllm111._att_index(layer)
        return attn_prefill(self, layer, query[:attn_metadata.num_actual_tokens], key[:attn_metadata.num_actual_tokens], value[:attn_metadata.num_actual_tokens],
                            output[:attn_metadata.num_actual_tokens], attn_metadata, l)
    C.forward = fwd


# ============================================================================================== GDN segmented wrapper
class SegGDN:
    def __init__(self, orig, j, fla):
        self.orig, self.j, self.fla = orig, j, fla

    def __call__(self, q, k, v, g, beta, initial_state, output_final_state, cu_seqlens=None, chunk_indices=None, chunk_offsets=None, use_qk_l2norm_in_kernel=False, **kw):
        j = self.j; bits = fq125.S['plan'][j][0]
        if not ST['live'] or ST['state'] == 'off' or bool((bits == 32).all()):
            ST['stats']['gdn_orig'] += 1
            return self.orig(q=q, k=k, v=v, g=g, beta=beta, initial_state=initial_state, output_final_state=output_final_state, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices,
                             chunk_offsets=chunk_offsets, use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, **kw)
        C = ST['C']; Wt = ST['Wtok']; lens = [L for L, _ in ST['lens']]; N = len(lens); Tm = max(lens)
        Wt = min(Wt, Tm); ns = (max(Tm - Wt, 0) + C - 1) // C; Tp = Wt + ns * C            # left-padded layout: columns [0, ns*C) = segments, last Wt columns = token level
        cu = [0]
        for L in lens: cu.append(cu[-1] + L)
        col = torch.arange(Tp, device=q.device)
        starts = torch.tensor(cu[:-1], device=q.device); ln = torch.tensor(lens, device=q.device)
        tpos = col[None, :] - (Tp - ln)[:, None]; valid = tpos >= 0                           # token index inside the sequence of every column
        gi = torch.where(valid, starts[:, None] + tpos, torch.zeros_like(tpos))                # [N, Tp]
        def pad(x, fill=None):
            y = x[0][gi.reshape(-1)].view(N, Tp, *x.shape[2:])
            if fill is not None: y = torch.where(valid.view(N, Tp, *[1] * (y.dim() - 2)), y, torch.full_like(y, fill))
            return y
        qp, kp, vp = pad(q), pad(k), pad(v); gp = pad(g, 0.0); bp = pad(beta, 0.0)
        st = torch.zeros(N + 1, v.shape[2], v.shape[3], k.shape[3], dtype=torch.float32, device=q.device)       # row 0 = vLLM's null slot (fq125 kernels skip slot <= 0)
        if initial_state is not None: st[1:] = initial_state
        ridx = torch.arange(1, N + 1, dtype=torch.int32, device=q.device); outs = []
        T0 = ns * C
        for s in range(ns):
            sl = slice(s * C, (s + 1) * C)
            o, sn = self.fla(q=qp[:, sl].contiguous(), k=kp[:, sl].contiguous(), v=vp[:, sl].contiguous(), g=gp[:, sl].contiguous(), beta=bp[:, sl].contiguous(), initial_state=st[1:].contiguous(),
                             output_final_state=True, cu_seqlens=None, use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel)
            outs.append(o); st[1:] = sn
            fq125.apply_prefill(st, ridx, j)                         # chunk-boundary fake quant (GGA, empty PW queue)
            ST['stats']['gdn_seg'] += 1
        if Wt > 0:                                                                          # token level = decode semantics (GGA + PW queue every token, fq125 fused kernel)
            if ns == 0: fq125.apply_prefill(st, ridx, j)
            tq = qp[:, T0:].transpose(0, 1).contiguous(); tk = kp[:, T0:].transpose(0, 1).contiguous(); tv = vp[:, T0:].transpose(0, 1).contiguous()
            tg = gp[:, T0:].transpose(0, 1).float().contiguous(); tb = bp[:, T0:].transpose(0, 1).float().contiguous()
            ot = fq128loop.loop_decode(st, ridx, j, tq, tk, tv, tg, tb)                       # [Wt, N, H, V], one launch for all Wt tokens
            ST['stats']['gdn_tok'] = ST['stats'].get('gdn_tok', 0) + 1
            outs.append(ot.transpose(0, 1))
        o = torch.cat(outs, 1)                                                              # [N, Tp, H, V]
        flat = torch.cat([o[i, Tp - lens[i]:] for i in range(N)], 0).unsqueeze(0)
        return flat, st[1:]


def patch_gdn(model):
    import vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn as QG
    n = 0
    for m in model.modules():
        if isinstance(m, QG.QwenGatedDeltaNetAttention):
            object.__setattr__(m, 'chunk_gated_delta_rule', SegGDN(m.chunk_gated_delta_rule, vllm111._layer_j(m.prefix), QG.fla_chunk_gated_delta_rule)); n += 1
    return n


# ============================================================================================== score hook
TR = json.load(open(a.traces)); FULL_BASE = [0]
for t in TR: FULL_BASE.append(FULL_BASE[-1] + len(t['gen_ids']))
SUB = json.load(open(a.sub)) if a.sub else list(range(len(TR)))
tf = torch.load(a.teacher_file, map_location='cpu', weights_only=False)
assert tf['ids'] == [x['id'] for x in TR], 'teacher file does not match these traces'
TS = [TR[i] for i in SUB]; nT = len(TS)
rows = torch.stack([torch.arange(FULL_BASE[i + 1] - NW, FULL_BASE[i + 1]) for i in SUB])                    # [nT, NW]
T_IDS = tf['top_ids'][rows].to(torch.int64).to(dev); T_LP = tf['top_lp'][rows].double().to(dev); del tf          # [nT, NW, K]
TOK = torch.tensor([t['gen_ids'][-NW:] for t in TS], dtype=torch.int64, device=dev)                           # target token of every scored position
assert all(len(t['gen_ids']) >= NW for t in TS)


def install_score(model):
    of = model.forward

    def fwd(*args, **kw):
        h = of(*args, **kw)
        if not ST['live']: return h
        lens = ST['lens']; hs = h[0] if isinstance(h, tuple) else h
        assert hs.shape[0] == sum(L for L, _ in lens), (hs.shape, sum(L for L, _ in lens))
        off = 0
        for (L, P), ti in zip(lens, ST['ti']):
            sel = hs[off + L - NW - 1: off + L - 1]; off += L
            lg = model.compute_logits(sel).float(); lp = torch.log_softmax(lg, -1)
            ids = T_IDS[ti]; Pm = T_LP[ti].exp(); Q = lp.gather(1, ids).double().exp()
            Pm = torch.cat([Pm, (1 - Pm.sum(1, keepdim=True)).clamp_min(0)], 1); Q = torch.cat([Q, (1 - Q.sum(1, keepdim=True)).clamp_min(0)], 1)
            M = 0.5 * (Pm + Q)
            jsd = 0.5 * (torch.special.xlogy(Pm, Pm) - torch.special.xlogy(Pm, M)).sum(1) + 0.5 * (torch.special.xlogy(Q, Q) - torch.special.xlogy(Q, M)).sum(1)
            ST['res'][ti] = (jsd, -lp.gather(1, TOK[ti][:, None])[:, 0], lp.argmax(-1) == ids[:, 0])
        return h
    model.forward = fwd


# ============================================================================================== engine
items = {x['id']: x for x in json.load(open(a.items))}
tok = AutoTokenizer.from_pretrained(a.model)
prompts = []
for t in TS:
    ids = tok(tok.apply_chat_template([{'role': 'user', 'content': items[t['id']]['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids
    assert len(ids) == t['n_in'], (t['id'], len(ids), t['n_in']); prompts.append(ids)
full = [prompts[i] + TS[i]['gen_ids'] for i in range(nT)]
MML = (max(len(x) for x in full) + 8 + 1023) // 1024 * 1024
order = sorted(range(nT), key=lambda i: len(full[i]))
groups = []; cur = []
for i in order:
    if cur and (sum(len(full[c]) for c in cur) + len(full[i]) > a.gt or (len(cur) + 1) * len(full[i]) > 3 * a.gt): groups.append(cur); cur = []   # real tokens per step <= gt; padded (GDN buffers) <= 3 gt
    cur.append(i)
if cur: groups.append(cur)
print(f'[fast128] traces {nT} tokens {sum(len(x) for x in full)} MML {MML} groups {[len(g) for g in groups]} kv {a.kv} state {a.state} C {a.C}', flush=True)
patch_attention()
llm = LLM(model=a.model, dtype='bfloat16', max_model_len=MML, gpu_memory_utilization=a.util, max_num_seqs=a.seqs or max(len(g) for g in groups), max_num_batched_tokens=max(MML, a.gt),
          enable_prefix_caching=False, enable_chunked_prefill=False, mamba_ssm_cache_dtype='float32', seed=0, limit_mm_per_prompt={'image': 0, 'video': 0},
          attention_backend='TRITON_ATTN', enforce_eager=True, additional_config={'gdn_prefill_backend': 'triton'})
eng = llm.llm_engine
ng = llm.apply_model(lambda m: (patch_gdn(m), install_score(m))[0]); print('[fast128] model loaded', f'{time.time() - T_PROC:.0f}s', 'gdn layers patched', ng, flush=True)


def set_plan(W, bits):
    Wt = torch.tensor(W, dtype=torch.float32); ST['QM'] = (2.0 ** Wt - 1.0).to(dev).contiguous()      # [8, 4, 2]
    bits = torch.as_tensor(bits, dtype=torch.int64)
    fq125.S['plan'] = {j: (bits[j].clone(), CAL['w'][k].clone()) for j, k in enumerate(KEYS)}; fq125.S['lay'].clear()


def run_plan(pid, W, bits):
    set_plan(W, bits); ST['res'] = [None] * nT; torch.cuda.synchronize(); t0 = time.time(); ST['live'] = True; tg = []
    for gr in groups:
        ST['lens'] = [(len(full[i]), len(prompts[i])) for i in gr]; ST['ti'] = list(gr)
        for i in gr:
            eng.add_request(f'{pid}r{i}', TokensPrompt(prompt_token_ids=full[i]), SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True, detokenize=False))
        left = len(gr); torch.cuda.synchronize(); tg0 = time.time()
        while left:
            outs = eng.step(); left -= sum(1 for o in outs if o.finished)
            if not outs and not eng.has_unfinished_requests(): raise RuntimeError('engine idle')
        torch.cuda.synchronize(); tg.append(time.time() - tg0)
    ST['live'] = False; torch.cuda.synchronize(); sec = time.time() - t0
    assert all(r is not None for r in ST['res']), 'missing score rows'
    jsd = torch.stack([r[0] for r in ST['res']]).cpu().numpy(); nll = torch.stack([r[1] for r in ST['res']]).cpu().numpy(); t1 = torch.stack([r[2] for r in ST['res']]).cpu().numpy()
    info = dict(id=pid, sec=sec, group_sec=tg, n=nT, nwin=NW, tokens=sum(len(x) for x in full), last512=float(jsd.mean(1).mean()), per_item=jsd.mean(1).tolist(), top1=float(t1.mean()),
                nll_mean=float(nll.mean()), jsd_tok_mean=float(jsd.mean()), whole=float(jsd.mean(1).mean()), pos8_16K=float(jsd.mean(1).mean()), top1_mean=float(t1.mean()), count_not_one=0, token_mismatch=0, preempted=0, over_rows=0, proc_sec=time.time() - T_PROC, C=a.C, W=a.W, kv=a.kv, state=a.state, stats=dict(ST['stats']), gpu=torch.cuda.get_device_name())
    os.makedirs(a.out, exist_ok=True)
    json.dump(info, open(f'{a.out}/{pid}.json', 'w'))
    if a.keep: np.savez(f'{a.out}/{pid}.npz', jsd=jsd, nll=nll, top1=t1)
    print(f'[fast128] {pid} last512 {info["last512"]:.6e} sec {sec:.2f} groups {[round(x, 2) for x in tg]} top1 {info["top1"]:.4f}', flush=True)
    return info


jobs = []
for f in [x for x in a.plans.split(',') if x]: d = json.load(open(f)); d.setdefault('id', os.path.basename(f)[:-5]); jobs.append(d)
if a.inbox and not a.serve:
    for f in sorted(os.listdir(a.inbox)):
        if f.endswith('.json'): jobs.append(json.load(open(f'{a.inbox}/{f}')))
for rep in range(a.repeat):
    for d in jobs: run_plan(d['id'] + (f'_rep{rep}' if a.repeat > 1 else ''), d['W'], d['state_bits'])
if a.serve:                                                      # worker loop (same inbox protocol as eval128: <inbox>/<id>.json, claims/<id> mkdir, STOP file, cells/<id>.json)
    os.makedirs(f'{a.inbox}/claims', exist_ok=True); last = time.time(); nd = 0
    while not os.path.exists(f'{a.inbox}/STOP'):
        job = None
        for f in sorted(os.listdir(a.inbox)):
            if not f.endswith('.json'): continue
            pid = f[:-5]
            if os.path.exists(f'{a.out}/{pid}.json'): continue
            try: os.mkdir(f'{a.inbox}/claims/{pid}')
            except FileExistsError: continue
            job = (pid, json.load(open(f'{a.inbox}/{f}'))); break
        if job is None:
            if time.time() - last > a.idle_exit: print('[fast128] idle exit', flush=True); break
            time.sleep(3); continue
        try: run_plan(job[0], job[1]['W'], job[1]['state_bits'])
        except Exception as e:
            import traceback; traceback.print_exc(); json.dump(dict(id=job[0], error=repr(e)), open(f'{a.out}/{job[0]}.err', 'w')); sys.exit(4)
        nd += 1; last = time.time()
print('[fast128] done', f'{time.time() - T_PROC:.0f}s', flush=True)
