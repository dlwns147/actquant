"""E-0165 cap165 (derived from E-0154 h154.py): FP32-state reference run on one 16K stream (real 128-token K3 KV path, stride-16 chunks) that DUMPS the per-layer GDN recurrence inputs:
q, k (as the replay path receives them: l2-normed by vLLM), v, g (log decay), beta, the gated-norm gate z, the chunk-start state S0 after the 16-token prompt, and for validation (trace arg --val) the core output o
(input of the gated norm) and the out_proj input of layers 0 and 12 for the first 2048 tokens.  Also dumps WT (out_proj as dense [4096,2560]), the gated-norm weight and eps once (--dump-w).
usage: python cap165.py --stream s.pt --out dir --capdir dir [--val] [--dump-w]"""
import argparse, json, os, sys, time
T_PROC = time.time()
os.environ.setdefault('VLLM_ENABLE_V1_MULTIPROCESSING', '0'); os.environ.setdefault('VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE', '0')
p = argparse.ArgumentParser()
p.add_argument('--stream', required=True); p.add_argument('--cells', default='ref=/SSD/actquant_rloop/E-0118/plans/plan_ALL32f.pt'); p.add_argument('--out', required=True)
p.add_argument('--gloc', default=''); p.add_argument('--gfull', default=''); p.add_argument('--perts', default='-1'); p.add_argument('--T', type=int, default=16384)
p.add_argument('--stride', type=int, default=16); p.add_argument('--nin', type=int, default=16); p.add_argument('--util', type=float, default=0.55)
p.add_argument('--plans', default='/SSD/actquant_rloop/E-0118/plans'); p.add_argument('--res', default='/SSD/actquant_rloop/E-0128/code/reservation.json')
p.add_argument('--model', default='/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16'); p.add_argument('--smoke-steps', type=int, default=0)
p.add_argument('--traces', default='0'); p.add_argument('--capdir', required=True); p.add_argument('--val', action='store_true'); p.add_argument('--dump-w', action='store_true'); p.add_argument('--tag', default='t0')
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
    if H['live'] and CAP is not None and H['done'] == 0 and idx.numel() == 1 and CAP['S0'][j] is None:
        CAP['S0'][j] = ssm[int(idx[0])].clone().float().cpu()          # [H,V,K] fp32 state after the 16-token prompt (plan ALL32f: nothing is rounded)
    return _ap(ssm, idx, j)


def rc_w(ssm, j, init, idx, has_init, cu, q, k, v, g, beta, out, tok0):
    if H['live'] and CAP is not None and H['done'] > 0:
        s_ = H['done']; n_ = q.shape[1]; assert s_ >= NIN and k.shape[1] == n_ == STRIDE, (s_, n_)
        CAP['q'][j, s_:s_ + n_] = q[0].to(torch.bfloat16); CAP['k'][j, s_:s_ + n_] = k[0].to(torch.bfloat16); CAP['v'][j, s_:s_ + n_] = v[0].to(torch.bfloat16)
        CAP['g'][j, s_:s_ + n_] = g[0].float(); CAP['b'][j, s_:s_ + n_] = beta[0].float(); CAP['n'][j] += n_
        if j == 0 and s_ == NIN: print('[cap] first chunk shapes q', tuple(q.shape), q.dtype, 'k', tuple(k.shape), 'v', tuple(v.shape), 'g', tuple(g.shape), g.dtype, 'has_init', has_init.tolist(), flush=True)
    return _rc(ssm, j, init, idx, has_init, cu, q, k, v, g, beta, out, tok0)


fq125.apply_prefill = ap_w; fq125.replay_chunk = rc_w
# ------------------------------------------------------------------------------------------------ hooks on the GDN modules + embedding perturbation
CAP = None; VAL = {}; WTD = {}; ACC = {}; YREF = None


def install_hooks(model):
    n = 0
    for name, m in model.named_modules():
        if isinstance(m, QG.QwenGatedDeltaNetAttention):
            j = fq125._layer_j(m.prefix)
            if a.dump_w:
                with torch.no_grad():
                    _r = m.out_proj(torch.eye(4096, dtype=torch.float32, device='cuda')); WTD[j] = (_r[0] if isinstance(_r, tuple) else _r).float().cpu()
                nw = m.norm; WTD[('norm', j)] = dict(w=nw.weight.detach().float().cpu(), eps=float(getattr(nw, 'variance_epsilon', getattr(nw, 'eps', 1e-6))), cls=type(nw).__name__, attrs=[x for x in dir(nw) if not x.startswith('_')][:60])

            def nhk(mod, inp, _j=j):
                if not H['live'] or CAP is None: return
                x, z = inp[0], inp[1]; s = H['done']; nt = z.shape[0]
                CAP['z'][_j, s:s + nt] = z.reshape(nt, 4096).to(torch.bfloat16)
                if a.val and _j in (0, 12) and s < 2048: VAL.setdefault(('o', _j), torch.zeros(2048, 32, 128, device='cuda'))[s:s + nt] = x.reshape(nt, 32, 128).float(); VAL.setdefault(('z', _j), torch.zeros(2048, 32, 128, device='cuda'))[s:s + nt] = z.reshape(nt, 32, 128).float()

            def phk(mod, inp, _j=j):
                if H['live'] and a.val and _j in (0, 12) and H['done'] < 2048:
                    s = H['done']; x = inp[0]; VAL.setdefault(('zin', _j), torch.zeros(2048, 4096, device='cuda'))[s:s + x.shape[0]] = x.reshape(x.shape[0], 4096).float()
            if getattr(m, '_fused_gdn_gated_rms_norm', None) is not None:
                _of = m._fused_gdn_gated_rms_norm

                def fw(*aa, _of=_of, _j=j, **kw):
                    if H['live'] and CAP is not None:
                        x, z = kw['x'], kw['z']; s = H['done']; nt = z.shape[0]
                        CAP['z'][_j, s:s + nt] = z.reshape(nt, 4096).to(torch.bfloat16)
                        if a.val and _j in (0, 12) and s < 2048:
                            VAL.setdefault(('o', _j), torch.zeros(2048, 32, 128, device='cuda'))[s:s + nt] = x.reshape(nt, 32, 128).float(); VAL.setdefault(('z', _j), torch.zeros(2048, 32, 128, device='cuda'))[s:s + nt] = z.reshape(nt, 32, 128).float()
                        H['fw'] = H.get('fw', 0) + 1
                    return _of(*aa, **kw)
                m._fused_gdn_gated_rms_norm = fw
            else: m.norm.register_forward_pre_hook(nhk)
            m.out_proj.register_forward_pre_hook(phk); n += 1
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


MML = int(os.environ.get('CAP_MML', 0)) or (T + 8 + 1023) // 1024 * 1024      # E-0179: CAP_MML override (MML=10240 hits a CUDA illegal address in vLLM warm-up; capacity only)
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
    global YREF, CAP
    set_cell(planp)
    H.update(mode='ref', pert=pert, step=0, done=0, spans=[], ytrace=None)
    TR['apply_prefill'].clear(); TR['replay'].clear()
    CAP = dict(q=torch.zeros(24, T, 16, 128, dtype=torch.bfloat16, device=dev), k=torch.zeros(24, T, 16, 128, dtype=torch.bfloat16, device=dev), v=torch.zeros(24, T, 32, 128, dtype=torch.bfloat16, device=dev),
               z=torch.zeros(24, T, 4096, dtype=torch.bfloat16, device=dev), g=torch.zeros(24, T, 32, device=dev), b=torch.zeros(24, T, 32, device=dev), n=[0] * 24, S0=[None] * 24)
    torch.cuda.synchronize(); t0 = time.time(); H['live'] = True
    eng.add_request('sr0', TokensPrompt(prompt_token_ids=ids), SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True, detokenize=False))
    left = 1; nst = 0
    while left:
        outs = eng.step(); nst += 1; left -= sum(1 for o in outs if o.finished)
        if a.smoke_steps and nst >= a.smoke_steps: break
        if not outs and not eng.has_unfinished_requests(): raise RuntimeError('engine idle')
    torch.cuda.synchronize(); sec = time.time() - t0; H['live'] = False
    print('[cap] fused-norm hook calls', H.get('fw'), 'z nonzero layers', int(sum(float(CAP['z'][j].float().abs().sum()) > 0 for j in range(24))), flush=True)
    print('[cap] n per layer', sorted(set(CAP['n'])), 'S0 present', sum(x is not None for x in CAP['S0']), f'{sec:.1f}s', flush=True)
    if a.smoke_steps: return
    assert H['done'] == T, ('stream not fully fed', H['done']); assert sorted(set(CAP['n'])) == [T - NIN], CAP['n']
    os.makedirs(a.capdir, exist_ok=True)
    for j in range(24):
        torch.save(dict(q=CAP['q'][j].cpu(), k=CAP['k'][j].cpu(), v=CAP['v'][j].cpu(), z=CAP['z'][j].cpu(), g=CAP['g'][j].cpu(), beta=CAP['b'][j].cpu(), S0=CAP['S0'][j], nin=NIN), f'{a.capdir}/{a.tag}_L{j}.pt')
    if a.val: torch.save({k_: v_.cpu() for k_, v_ in VAL.items()}, f'{a.capdir}/{a.tag}_val.pt')
    if a.dump_w: torch.save(WTD, f'{a.capdir}/WT_norm.pt')
    print(f'[cap] saved {a.tag} {sec:.1f}s peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB', flush=True)
    CAP = None


for pert in PERTS:
    for name, planp in CELLS:
        run(name, planp, pert)
    # the reference of this perturbation must be re-run for the next one (Yref buffer reused)
print('[h154] fq125 STATS', fq125.STATS, flush=True); print('[h154] done', f'{time.time() - T_PROC:.0f}s', flush=True)
