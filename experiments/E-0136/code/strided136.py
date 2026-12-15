"""E-0136 strided136: chunked-forward JSD (chunk 128, real cache path, GDN state fake-quantized after every chunk) of STATE plans, bf16 KV (no KV quantization),
over ALL generated positions, vs a teacher built the same way. Derived from E-0128 strided128_p2s.py (D-123 teacher = original Qwen3.5-4B bf16, D-124 chunked forward).
 modes: --teacher-out F : run cell ALL32f (fp32 state) and save top-128 ids / logprobs of every generated position (use with --model <original>)
        otherwise       : score cells vs --teacher-file F.  cell = name:planfile | name:UNIT:<gid>:<width> (fp32 everywhere except state group gid (layer*4 + head8) at width)
        name FLOOR = fp32 state (plan_ALL32f)."""
import argparse, json, os, sys, time
T_PROC = time.time()
os.environ.setdefault('VLLM_ENABLE_V1_MULTIPROCESSING', '0'); os.environ.setdefault('VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE', '0')
p = argparse.ArgumentParser()
p.add_argument('--traces', required=True); p.add_argument('--teacher-file', default=''); p.add_argument('--cells', default='', help='name:planfile | name:UNIT:gid:w, comma separated; FLOOR = fp32 state'); p.add_argument('--cellfile', default=''); p.add_argument('--teacher-out', default='')
p.add_argument('--strides', default='128'); p.add_argument('--out', required=True); p.add_argument('--sub', default=''); p.add_argument('--n', type=int, default=0)
p.add_argument('--nwin', type=int, default=512); p.add_argument('--K', type=int, default=128); p.add_argument('--util', type=float, default=0.8); p.add_argument('--keep', action='store_true')
p.add_argument('--plans', default='/SSD/actquant_rloop/E-0118/plans'); p.add_argument('--res', default='/SSD/actquant_rloop/E-0128/code/reservation.json')
p.add_argument('--items', default='items/pilot118.json'); p.add_argument('--model', default='/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16'); p.add_argument('--tmax', type=int, default=0)
a = p.parse_args()
os.environ['E111_LSTAR'] = '0'
CELLS = [c for c in (a.cells.split(',') if a.cells else []) if c]
if a.cellfile: CELLS += [l.strip() for l in open(a.cellfile) if l.strip()]
if a.teacher_out: CELLS = ['FLOOR']
STRIDES = [int(x) for x in a.strides.split(',')]
os.environ['E111_PK'] = json.dumps(dict(bits=[8, 4, 2], T={str(l): [1 << 28] * 3 for l in range(8)}))
import vllm111 as V
import torch, triton, triton.language as tl
import numpy as np
LUT = torch.full((2048,), 1 << 20, dtype=torch.int64, device='cuda')
import vllm121; vllm121.install('PK', None, LUT)
import fq125; fq125.install(f'{a.plans}/plan_ALL32f.pt')
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt
from transformers import AutoTokenizer
import vllm.v1.worker.gpu.model_runner as MR
import vllm.v1.core.sched.scheduler as SS
from vllm.v1.request import Request

_stage, _qmax_of, _fq_group_rt = V._stage, V._qmax_of, V._fq_group_rt


@triton.jit
def _kvq_prog2(Kc, Vc, BT, QSL, SL, NR, bt_stride, BS, sKb, sKt, sKh, sVb, sVt, sVh, CNT, T1, T2, T3, B1, B2, B3,
               MODE: tl.constexpr, G: tl.constexpr, D: tl.constexpr):
    """vllm111._kvq_prog with the chunked-prefill continuation: MODE 1, ql > 1 rows covering [s, e), s > 0: coded groups g < hi = (e-1)//G - 1; lo = (s-1)//G - 1 (groups below were coded
    by earlier chunks) unless the stage changed (sn != so): then every g < hi is re-coded at the new width (= decode's stage-switch rule). s == 0 identical to vllm111."""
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

# ---------------------------------------------------------------------------------------------------------------- data
TR = json.load(open(a.traces))
SUB = json.load(open(a.sub)) if a.sub else list(range(len(TR)))
if a.n: SUB = SUB[:a.n]
dev = torch.device('cuda'); K = a.K
TS = [TR[i] for i in SUB]; nT = len(TS)
LEN = [len(t['gen_ids'][:a.tmax] if a.tmax else t['gen_ids']) for t in TS]; LMAX = max(LEN)
if a.teacher_file:
    tf = torch.load(a.teacher_file, map_location='cpu', weights_only=False)
    assert tf['ids'] == [t['id'] for t in TS], 'teacher file does not match these traces'
    T_IDS = [x.to(torch.int64).to(dev) for x in tf['top_ids']]; T_LP = [x.double().to(dev) for x in tf['top_lp']]; del tf
else:
    T_IDS = [None] * nT; T_LP = [None] * nT
TOPS = [None] * nT
TOK = [torch.tensor(t['gen_ids'][:a.tmax] if a.tmax else t['gen_ids'], dtype=torch.int64, device=dev) for t in TS]
items = {x['id']: x for x in json.load(open(a.items))}
tok = AutoTokenizer.from_pretrained(a.model)
prompts = []
for t in TS:
    ids = tok(tok.apply_chat_template([{'role': 'user', 'content': items[t['id']]['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids
    assert len(ids) == t['n_in'], (t['id'], len(ids), t['n_in']); prompts.append(ids)
gens = [t['gen_ids'][:a.tmax] if a.tmax else t['gen_ids'] for t in TS]
full = [prompts[i] + gens[i] for i in range(nT)]
MML = (max(len(x) for x in full) + 8 + 1023) // 1024 * 1024
H = dict(ins=False, live=False, layout=None, done=[0] * nT, res=None, cnt=None, strideval=128, step=0, byid={}, calls=0)

# ---------------------------------------------------------------------------------------------------------------- scheduler: prompt whole at step 0, then `stride` tokens / request / step
_ntws = Request.num_tokens_with_spec.fget; _ntok = Request.num_tokens.fget


def _cap(self, n):
    if H['ins']:
        ni = self.sampling_params.extra_args['n_in']
        if self.num_computed_tokens < ni: return ni
    return n


Request.num_tokens_with_spec = property(lambda self: _cap(self, _ntws(self)))
Request.num_tokens = property(lambda self: _cap(self, _ntok(self)))
_sched = SS.Scheduler.schedule


def schedule(self, *sa, **sk):
    self.scheduler_config.long_prefill_token_threshold = 0 if H['step'] == 0 else H['strideval']
    H['step'] += 1; H['ins'] = H['live']
    try: out = _sched(self, *sa, **sk)
    finally: H['ins'] = False
    if H['step'] <= 3 or H['step'] % 100 == 0: print(f'[sched] step {H["step"]} cls {type(self).__name__} thr {self.scheduler_config.long_prefill_token_threshold} total {out.total_num_scheduled_tokens} reqs {len(out.num_scheduled_tokens)}', flush=True)
    return out


SS.Scheduler.schedule = schedule
_sort = MR.sort_batch_req_ids


def sort_ids(num_tokens_per_req, draft_tokens, decode_query_len):
    r = _sort(num_tokens_per_req, draft_tokens, decode_query_len)
    H['layout'] = [(x, int(num_tokens_per_req[x])) for x in r]
    return r


MR.sort_batch_req_ids = sort_ids


def rid2idx(rid):
    v = H['byid'].get(rid)
    if v is None:
        v = next(j for j in range(nT) if rid == f'sr{j}' or rid.startswith(f'sr{j}-')); H['byid'][rid] = v
    return v


def install_score(model):
    of = model.forward

    def fwd(*args, **kw):
        h = of(*args, **kw)
        lay = H['layout']; H['layout'] = None
        if not H['live'] or lay is None: return h
        hs = h[0] if isinstance(h, tuple) else h
        off = 0; H['calls'] += 1
        for rid, n in lay:
            i = rid2idx(rid); s = H['done'][i]; H['done'][i] = s + n
            ni = len(prompts[i]); L = len(gens[i]); w0 = ni - 1                                  # logits row at absolute position ni-1+t predicts generated token t
            lo = max(s, w0); hi = min(s + n, ni + L - 1)
            if hi > lo:
                sel = hs[off + (lo - s): off + (hi - s)]
                lg = model.compute_logits(sel).float(); lp = torch.log_softmax(lg, -1)
                ws = slice(lo - w0, hi - w0)
                if a.teacher_out:
                    tv, ti = lp.topk(K, -1)
                    if TOPS[i] is None: TOPS[i] = [torch.zeros(L, K, dtype=torch.int32), torch.zeros(L, K, dtype=torch.float32)]
                    TOPS[i][0][ws] = ti.int().cpu(); TOPS[i][1][ws] = tv.cpu()
                else:
                    ids = T_IDS[i][ws]; Pm = T_LP[i][ws].exp(); Q = lp.gather(1, ids).double().exp()
                    Pm = torch.cat([Pm, (1 - Pm.sum(1, keepdim=True)).clamp_min(0)], 1); Q = torch.cat([Q, (1 - Q.sum(1, keepdim=True)).clamp_min(0)], 1)
                    M = 0.5 * (Pm + Q)
                    jsd = 0.5 * (torch.special.xlogy(Pm, Pm) - torch.special.xlogy(Pm, M)).sum(1) + 0.5 * (torch.special.xlogy(Q, Q) - torch.special.xlogy(Q, M)).sum(1)
                    H['res'][0][i, ws] = jsd; H['res'][1][i, ws] = -lp.gather(1, TOK[i][ws][:, None])[:, 0]; H['res'][2][i, ws] = lp.argmax(-1) == ids[:, 0]
                H['cnt'][i, ws] += 1
            off += n
        return h
    model.forward = fwd


print(f'[strided128] traces {nT} tokens {sum(len(x) for x in full)} MML {MML} cells {CELLS} strides {STRIDES}', flush=True)
llm = LLM(model=a.model, dtype='bfloat16', max_model_len=MML, gpu_memory_utilization=a.util, max_num_seqs=max(nT, 8), max_num_batched_tokens=65536,
          enable_prefix_caching=False, enable_chunked_prefill=True, async_scheduling=False, mamba_ssm_cache_dtype='float32', seed=0,
          limit_mm_per_prompt={'image': 0, 'video': 0}, attention_backend='TRITON_ATTN', enforce_eager=True, additional_config={'gdn_prefill_backend': 'triton'})
eng = llm.llm_engine
llm.apply_model(lambda m: install_score(m))
print('[strided128] model loaded', f'{time.time() - T_PROC:.0f}s', flush=True)


def set_cell(cell):
    name = cell.split(':')[0]
    for l in range(8): V.PK['T'][str(l)] = [1 << 28] * 3                                 # no KV quantization
    if name == 'FLOOR': path = f'{a.plans}/plan_ALL32f.pt'
    elif ':UNIT:' in cell:
        _, _, gid, w = cell.split(':'); gid = int(gid); w = int(w)
        d = torch.load(f'{a.plans}/plan_ALL32f.pt', map_location='cpu', weights_only=False); keys = list(d['plan'].keys())
        b, ww = d['plan'][keys[gid // 4]]; b = b.clone(); b[(gid % 4) * 8:(gid % 4) * 8 + 8] = w; d['plan'][keys[gid // 4]] = (b, ww)
        path = f'/tmp/unit136_{os.getpid()}.pt'; torch.save(d, path)
    else: path = cell.split(':', 1)[1]
    fq125.load_plan(path); fq125.S['lay'].clear()
    return name


WIN = [('w0_2K', 0, 2048), ('w2_4K', 2048, 4096), ('w4_8K', 4096, 8192), ('w8_16K', 8192, 1 << 30)]


def run(cell, stride):
    name = set_cell(cell); tag = f'{name}_s{stride}'
    H['res'] = (torch.zeros(nT, LMAX, dtype=torch.float64, device=dev), torch.zeros(nT, LMAX, dtype=torch.float32, device=dev), torch.zeros(nT, LMAX, dtype=torch.bool, device=dev))
    H['cnt'] = torch.zeros(nT, LMAX, dtype=torch.int32, device=dev); H['done'] = [0] * nT; H['step'] = 0; H['strideval'] = stride; H['byid'] = {}; H['calls'] = 0
    pre0 = len(V.PREEMPTED); torch.cuda.synchronize(); t0 = time.time(); H['live'] = True; nst = 0
    for i in range(nT):
        eng.add_request(f'sr{i}', TokensPrompt(prompt_token_ids=full[i]), SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True, detokenize=False, extra_args=dict(n_in=len(prompts[i]))))
    left = nT
    while left:
        outs = eng.step(); nst += 1; left -= sum(1 for o in outs if o.finished)
        if not outs and not eng.has_unfinished_requests(): raise RuntimeError('engine idle')
    torch.cuda.synchronize(); sec = time.time() - t0; H['live'] = False
    assert all(H['done'][i] == len(full[i]) for i in range(nT)), 'a trace was not fully fed'
    cnt = H['cnt'].cpu(); valid = torch.arange(LMAX)[None, :] < torch.tensor(LEN)[:, None]; bad = int(((cnt != 1) & valid).sum()) + int(((cnt != 0) & ~valid).sum())
    if a.teacher_out:
        torch.save(dict(ids=[t['id'] for t in TS], top_ids=[x[0] for x in TOPS], top_lp=[x[1] for x in TOPS], lens=LEN, model=a.model), a.teacher_out)
        print(f'[strided136] teacher saved {a.teacher_out} sec {sec:.1f} bad {bad}', flush=True); return
    jsd = H['res'][0].cpu().numpy(); nll = H['res'][1].cpu().numpy(); t1 = H['res'][2].cpu().numpy()
    def agg(lo_f, hi_f):                                                              # mean over positions in the window per trace, then over traces that have any
        pi = []
        for i in range(nT):
            lo, hi = lo_f(LEN[i]), min(hi_f(LEN[i]), LEN[i])
            if hi > lo: pi.append(float(jsd[i, lo:hi].mean()))
        return dict(mean=float(np.mean(pi)) if pi else None, n=len(pi), per_item=pi)
    win = {n: agg(lambda L, lo=lo: lo, lambda L, hi=hi: hi) for n, lo, hi in WIN}
    win['last512'] = agg(lambda L: max(L - 512, 0), lambda L: L); win['all'] = agg(lambda L: 0, lambda L: L)
    pos = [jsd[i, :LEN[i]] for i in range(nT)]
    info = dict(id=tag, cell=cell, stride=stride, sec=sec, steps=nst, n=nT, tokens=sum(len(x) for x in full), win=win, per_item_all=[float(x.mean()) for x in pos],
                top1=float(np.mean([t1[i, :LEN[i]].mean() for i in range(nT)])), nll_mean=float(np.mean([nll[i, :LEN[i]].mean() for i in range(nT)])),
                count_not_one=bad, preempted=len(V.PREEMPTED) - pre0, proc_sec=time.time() - T_PROC, gpu=torch.cuda.get_device_name(), model=a.model)
    os.makedirs(a.out, exist_ok=True); json.dump(info, open(f'{a.out}/{tag}.json', 'w'))
    print(f'[strided136] {tag} all {win["all"]["mean"]:.6e} last512 {win["last512"]["mean"]:.6e} sec {sec:.1f} steps {nst} bad {bad} pre {info["preempted"]} top1 {info["top1"]:.4f}', flush=True)


for stride in STRIDES:
    for cell in CELLS: run(cell, stride)
print('[strided136] done', f'{time.time() - T_PROC:.0f}s', flush=True)
