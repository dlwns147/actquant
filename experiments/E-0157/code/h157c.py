"""E-0154 h154 v1: capture harness (derived from E-0128 p74 strided128_p74.py: same KV / state path, no teacher, no eviction, no scoring).
One generic text stream (ids [T+1]) = ONE vLLM request: step 0 = prompt of n_in tokens (prompt-end GGA = MODE 0), then chunks of `stride` tokens (default 16) with the per-token deployed
codec replay inside every chunk (fq125.replay_chunk). Forward hooks on the 24 GDN modules read y_{l,t} = the module's return value (after gated norm and out_proj).
cells: name=planpath,...  (first = reference 'ref=<plan_ALL32f.pt>'); every cell uses the same K3 KV (W=[3]*16) and the same W4 weights.
mode per cell: ref -> stores Yref[24,T,H] (fp32 on GPU); other cells -> per-(layer, token) sums against Yref:  cw=(g.delta)^2 (token-local g), cf=(gfull.delta)^2, cu=||delta||^2.
--pert p: one-ulp-of-rounding noise (relative 2^-9) on the embedding rows of the chunk that starts at position p (reference AND every plan get it) = same-plan control.
usage: python h154.py --stream s.pt --cells ref=...,P50D7=... --out dir [--gloc gloc.pt --gfull gfull.pt] [--perts 0,64,256,1024] [--T 16384]"""
import argparse, json, os, sys, time
T_PROC = time.time()
os.environ.setdefault('VLLM_ENABLE_V1_MULTIPROCESSING', '0'); os.environ.setdefault('VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE', '0')
p = argparse.ArgumentParser()
p.add_argument('--stream', required=True); p.add_argument('--cells', required=True); p.add_argument('--out', required=True)
p.add_argument('--gloc', default=''); p.add_argument('--gfull', default=''); p.add_argument('--perts', default='-1'); p.add_argument('--T', type=int, default=16384)
p.add_argument('--stride', type=int, default=16); p.add_argument('--nin', type=int, default=16); p.add_argument('--util', type=float, default=0.55)
p.add_argument('--plans', default='/SSD/actquant_rloop/E-0118/plans'); p.add_argument('--res', default='/SSD/actquant_rloop/E-0128/code/reservation.json')
p.add_argument('--model', default='/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16'); p.add_argument('--smoke-steps', type=int, default=0)
p.add_argument('--traces', default='0')
a = p.parse_args()
os.environ['E111_LSTAR'] = '0'
CELLS = [c.split('=', 1) for c in a.cells.split(',')]; assert CELLS[0][0] == 'ref', 'first cell must be ref=<plan_ALL32f.pt>'
PERTS = [int(x) for x in a.perts.split(',')]
import sched118 as _S118
import sched121
MODEL = json.load(open(a.res))['model']
KVW = [[[3, 3]] * 4] * 8
SCH = sched121.Sched(MODEL, 'static', 'PK', 1000e6, W=KVW)
import vllm111 as V
import torch, triton, triton.language as tl
import numpy as np
LUT = torch.full((2048,), 1 << 20, dtype=torch.int64, device='cuda')
import vllm121; import vllm113 as E113
vllm121.install('M', None, LUT, W=SCH.W)
import fq125; fq125.install(f'{a.plans}/plan_ALL32f.pt'); import p69_gdn32; p69_gdn32.install()
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt
import vllm.v1.worker.gpu.model_runner as MR
import vllm.v1.core.sched.scheduler as SS
from vllm.v1.request import Request
import vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn as QG
_stage, _qmax_of, _fq_group_rt = V._stage, V._qmax_of, V._fq_group_rt


@triton.jit
def _kvq_prog2(Kc, Vc, BT, QSL, SL, NR, bt_stride, BS, sKb, sKt, sKh, sVb, sVt, sVh, CNT, T1, T2, T3, B1, B2, B3,
               MODE: tl.constexpr, G: tl.constexpr, D: tl.constexpr):
    """identical to E-0128 strided128_p74._kvq_prog2 (chunk-continuation KV coder)."""
    r = tl.program_id(0); h = tl.program_id(1)
    nr = tl.load(NR)
    if r < nr:
        q0 = tl.load(QSL + r); q1 = tl.load(QSL + r + 1); ql = q1 - q0
        e = tl.load(SL + r); s = e - ql
        if MODE == 0:
            if ql == 1:
                sn = _stage(e, T1, T2, T3); so = _stage(s, T1, T2, T3)
                if sn > 0:
                    qm = _qmax_of(sn, B1, B2, B3)
                    if (sn != so) & (s >= 2 * G):
                        for g in range(0, s // G - 1):
                            _fq_group_rt(Kc, Vc, BT, r, g, h, bt_stride, BS, sKb, sKt, sKh, sVb, sVt, sVh, qm, G, D)
                        if h == 0: tl.atomic_add(CNT + 2, 1)
                    elif (s % G == 0) & (s >= 2 * G):
                        _fq_group_rt(Kc, Vc, BT, r, s // G - 2, h, bt_stride, BS, sKb, sKt, sKh, sVb, sVt, sVh, qm, G, D)
                        if h == 0: tl.atomic_add(CNT, 1)
        else:
            if ql > 1:
                sn = _stage(e, T1, T2, T3)
                if sn > 0:
                    qm = _qmax_of(sn, B1, B2, B3)
                    hi = (e - 1) // G - 1
                    lo = 0
                    if s > 0:
                        so = _stage(s, T1, T2, T3)
                        lo = tl.maximum((s - 1) // G - 1, 0)
                        if sn != so: lo = 0
                    for g in range(lo, hi):
                        _fq_group_rt(Kc, Vc, BT, r, g, h, bt_stride, BS, sKb, sKt, sKh, sVb, sVt, sVh, qm, G, D)
                        if h == 0: tl.atomic_add(CNT + 1, 1)


V._kvq_prog = _kvq_prog2
# ------------------------------------------------------------------------------------------------ data
dev = torch.device('cuda'); T = a.T; NIN = a.nin; STRIDE = a.stride
ST = torch.load(a.stream, weights_only=False); ids = [int(x) for x in ST['ids']][:T]; assert len(ids) == T, (len(ids), T)
assert (T - NIN) % STRIDE == 0, 'every chunk must have exactly `stride` tokens (a 1-token chunk takes the decode kernel)'
GLOC = torch.load(a.gloc, map_location='cpu', weights_only=False).to(dev) if a.gloc else None     # [24, T, 2560] fp32
GFULL = torch.load(a.gfull, map_location='cpu', weights_only=False).to(dev) if a.gfull else None
H = dict(live=False, step=0, done=0, layout=None, mode='ref', pert=-1, trace=[], ytrace=None)
_ntws = Request.num_tokens_with_spec.fget; _ntok = Request.num_tokens.fget


def _cap(self, n):
    if H['ins']:
        comp = self.num_computed_tokens
        if comp < NIN: return NIN
        return min(n, comp + STRIDE)      # a lone request ignores long_prefill_token_threshold (scheduler.py:801), so the stride cap is applied here
    return n


H['ins'] = False
Request.num_tokens_with_spec = property(lambda self: _cap(self, _ntws(self)))
Request.num_tokens = property(lambda self: _cap(self, _ntok(self)))
_sched = SS.Scheduler.schedule


def schedule(self, *sa, **sk):
    self.scheduler_config.long_prefill_token_threshold = 0 if H['step'] == 0 else STRIDE
    H['step'] += 1; H['ins'] = H['live']
    try: out = _sched(self, *sa, **sk)
    finally: H['ins'] = False
    if H['live'] and H['step'] <= 3: print(f'[sched] step {H["step"]} thr {self.scheduler_config.long_prefill_token_threshold} total {out.total_num_scheduled_tokens} live {H["live"]} pc {self.scheduler_config.enable_chunked_prefill}', flush=True)
    return out


SS.Scheduler.schedule = schedule
_sort = MR.sort_batch_req_ids


def sort_ids(num_tokens_per_req, draft_tokens, decode_query_len):
    r = _sort(num_tokens_per_req, draft_tokens, decode_query_len)
    H['layout'] = [(x, int(num_tokens_per_req[x])) for x in r]
    return r


MR.sort_batch_req_ids = sort_ids
# ------------------------------------------------------------------------------------------------ dispatch trace (wrap the fq125 entry points the GDN core calls as module globals)
TR = dict(apply_prefill=[], replay=[], fdec=0)
_ap, _rc = fq125.apply_prefill, fq125.replay_chunk


def _nz(j, ssm, idx):
    Q = fq125._queue(j, ssm)[1]
    return [int((Q[int(i)] != 0).sum()) for i in idx.tolist()]


def ap_w(ssm, idx, j):
    if H['live'] and idx.numel():
        TR['apply_prefill'].append(dict(step=H['step'], j=j, idx=[int(i) for i in idx.tolist()], n=int(idx.numel()), nz_before=_nz(j, ssm, idx) if j in (0, 12) else None))
    return _ap(ssm, idx, j)


def rc_w(ssm, j, init, idx, has_init, cu, q, k, v, g, beta, out, tok0):
    if not (H['live'] and j in (0, 12)): return _rc(ssm, j, init, idx, has_init, cu, q, k, v, g, beta, out, tok0)
    l0 = fq125.STATS.get('rep_launch', 0); b = _nz(j, ssm, idx)
    r = _rc(ssm, j, init, idx, has_init, cu, q, k, v, g, beta, out, tok0)
    TR['replay'].append(dict(step=H['step'], j=j, idx=[int(i) for i in idx.tolist()], has_init=[bool(x) for x in has_init.tolist()], cu=[int(x) for x in cu.tolist()],
                             nz_before=b, nz_after=_nz(j, ssm, idx), launches=fq125.STATS.get('rep_launch', 0) - l0, q_len=int(q.shape[1]), HC=int(fq125._layer(j, ssm.device)['HC'])))
    return r


fq125.apply_prefill = ap_w; fq125.replay_chunk = rc_w
# ------------------------------------------------------------------------------------------------ hooks on the GDN modules + embedding perturbation
YREF = None; ACC = {}; ZREF = None; WT = {}; ZIN = {}


def install_hooks(model):
    n = 0
    for name, m in model.named_modules():
        if isinstance(m, QG.QwenGatedDeltaNetAttention):
            j = fq125._layer_j(m.prefix)
            with torch.no_grad():
                _r = m.out_proj(torch.eye(4096, dtype=torch.float32, device='cuda')); WT[j] = (_r[0] if isinstance(_r, tuple) else _r).float().contiguous()   # y = z @ WT  (z = per-head gated-norm output, 32 x 128)
            assert WT[j].shape == (4096, 2560), WT[j].shape

            def phk(mod, inp, _j=j):
                if H['live']: ZIN[_j] = inp[0].detach().float()
            m.out_proj.register_forward_pre_hook(phk)

            def hk(mod, inp, out, _j=j):
                H['hk'] = H.get('hk', 0) + 1
                if not H['live']: return
                H['hkl'] = H.get('hkl', 0) + 1
                y = out[0] if isinstance(out, tuple) else out
                s = H['done']; nt = y.shape[0]
                if H['mode'] == 'ref':
                    YREF[_j, s:s + nt] = y.float(); ZREF[_j, s:s + nt] = ZIN[_j]
                    if H['ytrace'] is not None and _j in (0, 12): H['ytrace'].append((_j, s, nt))
                else:
                    d = y.float() - YREF[_j, s:s + nt]
                    if os.environ.get('H154DBG') and s in (16, 32, 160) and _j in (0, 1, 12, 23): print(f'[dbg] j {_j} s {s} nt {nt} max|d| {float(d.abs().max()):.3e} max|y| {float(y.abs().max()):.3e} max|ref| {float(YREF[_j, s:s+nt].abs().max()):.3e} same_ptr {y.data_ptr()==YREF.data_ptr()}', flush=True)
                    ACC['cu'][_j, s:s + nt] = (d * d).sum(-1)
                    if GLOC is not None:
                        ACC['cw'][_j, s:s + nt] = ((d * GLOC[_j, s:s + nt]).sum(-1)) ** 2
                        dz = ZIN[_j] - ZREF[_j, s:s + nt]; u = GLOC[_j, s:s + nt] @ WT[_j].T          # u = W^T g: the head-h readout term is c_h = u_h . dz_h, and sum_h c_h = g . delta
                        ACC['ch'][_j, s:s + nt] = (u.view(nt, 32, 128) * dz.view(nt, 32, 128)).sum(-1)
                    if GFULL is not None: ACC['cf'][_j, s:s + nt] = ((d * GFULL[_j, s:s + nt]).sum(-1)) ** 2
            m.out_proj.register_forward_hook(hk); n += 1      # y = the GDN module's return value = out_proj output (hooks on the module itself never fire: the decoder layer path bypasses __call__)
    root = model.language_model.model if hasattr(model, 'language_model') else model.model
    g = torch.Generator(device='cpu'); 

    def ehk(mod, inp, out):
        if not H['live'] or H['pert'] < 0: return
        s = H['done']; nt = out.shape[0]
        if s == H['pert'] and nt == STRIDE:
            g.manual_seed(1234 + s); nz = torch.randn(out.shape, generator=g).to(out.device)
            return out * (1.0 + 2.0 ** -9 * nz.to(out.dtype))
    root.embed_tokens.register_forward_hook(ehk)
    return n


def install_score(model):
    of = model.forward

    def fwd(*args, **kw):
        h = of(*args, **kw)
        lay = H['layout']; H['layout'] = None
        if H['live'] and lay is not None:
            assert len(lay) == 1, lay
            H['spans'].append((H['done'], lay[0][1])); H['done'] += lay[0][1]
        return h
    model.forward = fwd


MML = (T + 8 + 1023) // 1024 * 1024
print(f'[h154 v1] T {T} nin {NIN} stride {STRIDE} cells {[c[0] for c in CELLS]} perts {PERTS} MML {MML}', flush=True)
llm = LLM(model=a.model, dtype=os.environ.get('P69_DTYPE', 'bfloat16'), max_model_len=MML, gpu_memory_utilization=a.util, max_num_seqs=4, max_num_batched_tokens=65536,
          enable_prefix_caching=False, enable_chunked_prefill=True, async_scheduling=False, mamba_ssm_cache_dtype='float32', seed=0,
          limit_mm_per_prompt={'image': 0, 'video': 0}, attention_backend='TRITON_ATTN', enforce_eager=True, additional_config={'gdn_prefill_backend': 'triton'})
eng = llm.llm_engine
nh = llm.apply_model(lambda m: install_hooks(m)); print('[h154] hooks', nh, flush=True)
llm.apply_model(lambda m: install_score(m))
H['spans'] = []
print('[h154] model loaded', f'{time.time() - T_PROC:.0f}s', flush=True)


def set_cell(planp):
    W = SCH.W; vllm121.MIX['W'] = W; vllm121.MIX['QM'] = (2.0 ** torch.tensor(W, dtype=torch.float32) - 1.0).cuda().contiguous()
    ET = E113.T; ET['step'] = None
    fq125.load_plan(planp); fq125.S['lay'].clear()


def run(name, planp, pert):
    global YREF, ZREF
    set_cell(planp)
    H.update(mode='ref' if name == 'ref' else 'plan', pert=pert, step=0, done=0, spans=[], ytrace=[] if name == 'ref' else None)
    TR['apply_prefill'].clear(); TR['replay'].clear(); r0 = dict(fq125.STATS)
    if name == 'ref':
        if YREF is None: YREF = torch.zeros(24, T, 2560, dtype=torch.float32, device=dev); ZREF = torch.zeros(24, T, 4096, dtype=torch.float32, device=dev)
    else:
        ACC.update({k: torch.zeros(24, T, dtype=torch.float32, device=dev) for k in ('cu', 'cw', 'cf')}); ACC['ch'] = torch.zeros(24, T, 32, dtype=torch.float32, device=dev)
    torch.cuda.synchronize(); t0 = time.time(); H['live'] = True
    eng.add_request('sr0', TokensPrompt(prompt_token_ids=ids), SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True, detokenize=False))
    left = 1; nst = 0
    while left:
        outs = eng.step(); nst += 1; left -= sum(1 for o in outs if o.finished)
        if a.smoke_steps and nst >= a.smoke_steps: break
        if not outs and not eng.has_unfinished_requests(): raise RuntimeError('engine idle')
    torch.cuda.synchronize(); sec = time.time() - t0; H['live'] = False
    if a.smoke_steps: return
    assert H['done'] == T, ('stream not fully fed', H['done'])
    sp = H['spans']; print('[h154] spans', len(sp), sp[:4], sp[-3:], flush=True)
    assert sp[0] == (0, NIN) and all(n == STRIDE for _, n in sp[1:]) and all(sp[i][0] + sp[i][1] == sp[i + 1][0] for i in range(len(sp) - 1)), 'chunk spans'
    tag = f'{name}_pert{pert}'
    print('[h154] hook calls', H.get('hk'), 'live', H.get('hkl'), flush=True)
    info = dict(cell=name, plan=planp, pert=pert, sec=sec, steps=nst, tokens_per_s=T / sec, spans_first=sp[:3], spans_last=sp[-2:], n_spans=len(sp), gpu=torch.cuda.get_device_name(),
                peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30, attn=str(llm.llm_engine.vllm_config.attention_config.backend) if hasattr(llm.llm_engine, 'vllm_config') else None,
                stats={k: fq125.STATS.get(k, 0) - r0.get(k, 0) for k in fq125.STATS if isinstance(fq125.STATS.get(k, 0), (int, float))})
    os.makedirs(a.out, exist_ok=True)
    if name != 'ref':
        np.savez(f'{a.out}/{tag}.npz', **{k: ACC[k].cpu().numpy() for k in ('cu', 'cw', 'cf')})
        chv = ACC['ch']; np.savez_compressed(f'{a.out}/{tag}_ch.npz', ch=chv.cpu().numpy(), cw_head_sum=(chv ** 2).sum(1).cpu().numpy())
        kk = (chv.sum(-1) ** 2); info['ch_check_rel'] = float((kk - ACC['cw']).abs().sum() / ACC['cw'].abs().sum().clamp_min(1e-30)) if GLOC is not None else None      # sum_h c_h squared must equal cw
        info.update({k: float(ACC[k].sum(0).mean()) for k in ('cu', 'cw', 'cf')})
        info['nonfinite'] = int(sum((~torch.isfinite(ACC[k])).sum() for k in ('cu', 'cw', 'cf')))
    ap = TR['apply_prefill']; rp = TR['replay']
    info['trace'] = dict(apply_prefill_calls=len(ap), apply_prefill_steps=sorted({x['step'] for x in ap})[:5], apply_prefill_j0=[x for x in ap if x['j'] == 0][:3],
                         replay_calls=len(rp), replay_j0_first=[x for x in rp if x['j'] == 0][:4], replay_j0_last=[x for x in rp if x['j'] == 0][-2:],
                         replay_launch_set=sorted({x['launches'] for x in rp}), replay_has_init_all=all(all(x['has_init']) for x in rp), q_len_set=sorted({x['q_len'] for x in rp}),
                         nz_carry_ok=all(rp[i]['nz_after'] == rp[i + 1]['nz_before'] for i in range(len(rp) - 1) if rp[i]['j'] == rp[i + 1]['j']),
                         nz_after_set_j0=sorted({tuple(x['nz_after']) for x in rp if x['j'] == 0})[:6], steps_with_prefill=len(rp) // 2)
    json.dump(info, open(f'{a.out}/{tag}.json', 'w'), default=str)
    print(f'[h154] {tag} {sec:.1f}s {T / sec:.0f} tok/s peak {info["peak_gib"]:.1f} GiB ' + ' '.join(f'{k} {info[k]:.4e}' for k in ('cu', 'cw', 'cf') if k in info), flush=True)


for pert in PERTS:
    for name, planp in CELLS:
        if os.path.exists(f'{a.out}/{name}_pert{pert}.json') and name != 'ref': continue
        run(name, planp, pert)
    # the reference of this perturbation must be re-run for the next one (Yref buffer reused)
print('[h154] fq125 STATS', fq125.STATS, flush=True); print('[h154] done', f'{time.time() - T_PROC:.0f}s', flush=True)
