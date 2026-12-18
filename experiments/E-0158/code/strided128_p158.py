"""E-0128 p72 = strided128_p69f.py copy: K3 KV kept ON for PLAN cells (no 2nd PK install), per-position npz (jsd, top1) saved. Teacher = PLAN cell with state fp32 (DUMP).\nE-0128 p8 = p7 with eviction machinery NOT patched in (vllm113 stock _step/_pre, LUT huge = no eviction, no cap, every token kept); all cells quantization-only. p7 docstring: (= p2s + SnapKV-D eviction / compaction ON inside the chunked forward, MIX plan cells, whole-trace JSD). p2s docstring follows.
E-0128 p2s: search-repo strided JSD protocol (utils/eval.py eval_loss, prefill_prompt + stride) on the vLLM hybrid runner. NO decode replay.
 request = prompt + A0 trace as ONE vLLM prompt, max_tokens 1. Scheduler (Scheduler.schedule wrapped):
   step 0 : the prompt only (every request's first n_in tokens in one step = search's `model(prompt_input)`), long_prefill_token_threshold 0.
   step >0: scheduler_config.long_prefill_token_threshold = stride -> every running request gets exactly `stride` trace tokens per engine step (chunked prefill;
            budget max_num_batched_tokens 65536 >= 120 x stride) = search's `for start in range(prompt_len, total, stride): model(chunk, past_key_values)`.
 KV   : vllm121 PK path (KIVI g128 + Hadamard, progressive 16/8/4/2 schedule of sched121 at cap M) with a chunk-continuation version of vllm111._kvq_prog (MODE 1, s > 0):
        post-attention kernel codes every group g < (e-1)//128 - 1 not yet coded, and re-codes all of them at the new width when the stage changes inside the chunk.
        Compaction (SnapKV-D) is OFF (LUT = huge): this is the quantization-only score; compaction cells are labelled in the analysis.
 state: fq125 in place (E125_FQ=1 path). fq125 core wrapper runs apply_prefill (GGA, PW queue emptied) after EVERY chunk of a prefill row = state fake-quantized after every chunk;
        ql == 1 rows (a 1-token last chunk) use the fused decode kernel. PK cells use plan_ALL32f (fp32 state).
 score: logits of the last NW (512) trace positions (hidden states selected inside model.forward, row layout from the model runner's sort_batch_req_ids), JSD vs the A0 teacher
        (E-0118 p6 teacher_A0.pt, top-128 + rest, same formula as p6), mean over positions then traces. Several (cell, stride) jobs per loaded model.
usage: python strided128_p2s.py --traces p6/traces118p6.json --teacher-file p6/teacher_A0.pt --cells PK:128,S20:128,A0:0 --strides 8,32,128 --out cells_p2s [--sub sub40.json]"""
import argparse, json, os, sys, time
T_PROC = time.time()
os.environ.setdefault('VLLM_ENABLE_V1_MULTIPROCESSING', '0'); os.environ.setdefault('VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE', '0')
p = argparse.ArgumentParser()
p.add_argument('--traces', required=True); p.add_argument('--teacher-file', default=''); p.add_argument('--dump-teacher', default=''); p.add_argument('--cells', required=True, help='arm:M[,arm:M]; arm PK | S15..S50 | ALL16 | A0 (no quantization; M ignored)')
p.add_argument('--strides', default='128'); p.add_argument('--out', required=True); p.add_argument('--sub', default=''); p.add_argument('--n', type=int, default=0)
p.add_argument('--state-only', action='store_true'); p.add_argument('--dumpdir', default=''); p.add_argument('--refdir', default=''); p.add_argument('--ckpt', default='512,1024,2048,3072,4096,5120,6144,7168,8192,9216,10240,11264,12288,13312,14336,15360,16384'); p.add_argument('--dump-tags', default='F32')
p.add_argument('--stat', action='store_true', help='E-0158: state hook (cmp against --refdir dumps) AND scoring in one run'); p.add_argument('--sw', type=int, default=0, help='switch trace position: fp32 state before, the cell plan after'); p.add_argument('--ymodes', default='', help='per cell: 0 deployed scales | 1 scales fitted on the fp32 shadow state | 2 scales fitted on the state being coded (no-op check)'); p.add_argument('--wplan', default='')
p.add_argument('--nwin', type=int, default=512); p.add_argument('--K', type=int, default=128); p.add_argument('--util', type=float, default=0.8); p.add_argument('--keep', action='store_true'); p.add_argument('--noscore-whole', action='store_true')
p.add_argument('--pfx', action='store_true', help='p69f: prefix reuse - cache the reference layer-input activations once per layer, cells of that layer skip the layers before it'); p.add_argument('--plans', default='/SSD/actquant_rloop/E-0118/plans'); p.add_argument('--res', default='/SSD/actquant_rloop/E-0128/code/reservation.json')
p.add_argument('--items', default='items/pilot118.json'); p.add_argument('--model', default='/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16'); p.add_argument('--tmax', type=int, default=0); p.add_argument('--kvtok', type=int, default=300000)
a = p.parse_args()
os.environ['E111_LSTAR'] = '0'
def parse_cell(c):
    """ARM:M | ARM:M! (! = eviction OFF) | PLAN=<dir>=<tag>:M[!]  (dir has runs.json + kv_<tag>.json + plan_<tag>.pt from mkrun128.py)"""
    noev = c.endswith('!'); c = c.rstrip('!'); head, M = c.rsplit(':', 1)
    if head.startswith('PLAN='): _, d, tag = head.split('='); return ('PLAN', int(M), noev, d, tag)
    return (head, int(M), noev, None, None)


CELLS = [parse_cell(c) for c in a.cells.split(',')]; YMS = [int(x) for x in a.ymodes.split(',')] if a.ymodes else [0] * len(CELLS); STRIDES = [int(x) for x in a.strides.split(',')]
PLANMODE = any(c[0] == 'PLAN' for c in CELLS); assert not PLANMODE or all(c[0] == 'PLAN' for c in CELLS), 'one process = PK-family cells OR PLAN cells'
import sched118 as _S118
import sched121
MODEL = json.load(open(a.res))['model']


PRUNS = {}


def mksched(arm, M, d=None, tag=None):
    if arm == 'PK': return sched121.Sched(MODEL, 'PK', 'PK', M * 1e6)
    if arm == 'A0': return None
    if arm == 'PLAN':
        if d not in PRUNS: PRUNS[d] = json.load(open(f'{d}/runs.json'))
        r = PRUNS[d][tag]; W = json.load(open(f'{d}/{r["kvplan"]}'))['W']
        if r['state'] == 'fp32': return sched121.Sched(MODEL, 'static', 'PK', M * 1e6, W=W)
        if r['state'] in sched121.FIXED: return sched121.Sched(MODEL, 'static', r['state'], M * 1e6, W=W)
        return sched121.Sched(MODEL, 'static', r['state'], M * 1e6, W=W, fixed=r['state_bytes'] + _S118.SCR + _S118.CONV)
    return sched121.Sched(MODEL, 'PK', arm, M * 1e6)


SCH0 = next((mksched(c[0], c[1], c[3], c[4]) for c in CELLS if c[0] != 'A0'), None) or sched121.Sched(MODEL, 'PK', 'PK', 128e6)
if not PLANMODE: os.environ['E111_PK'] = json.dumps(dict(bits=[8, 4, 2], T={str(l): SCH0.T for l in range(8)}))
import vllm111 as V
import torch, triton, triton.language as tl
import numpy as np
LUT = torch.full((2048,), 1 << 20, dtype=torch.int64, device='cuda')
import vllm121; import vllm113 as E113
if PLANMODE: vllm121.install('M', None, LUT, W=SCH0.W)
if PLANMODE and os.environ.get('P68_NOKV') == '1':
    V.kv_fq = lambda *a_, **k_: None; print('[p68] KV fake-quant hook disabled (bf16 KV)', flush=True)
elif not PLANMODE: vllm121.install('PK', None, LUT)   # p72: PLAN cells keep the static 'M' KV install (K3 from kvplan W)
import fq125; fq125.install(f'{a.plans}/plan_ALL32f.pt'); import p69_gdn32; p69_gdn32.install()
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
DUMP = bool(a.dump_teacher) or a.state_only
dev = torch.device('cuda'); NW = a.nwin; K = a.K
TS = [TR[i] for i in SUB]; nT = len(TS)
if DUMP:
    assert not a.teacher_file
    T_IDS = [torch.zeros(len(TR[i]['gen_ids']), K, dtype=torch.int32, device=dev) for i in SUB]; T_LP = [torch.zeros(len(TR[i]['gen_ids']), K, dtype=torch.float32, device=dev) for i in SUB]
else:
    tf = torch.load(a.teacher_file, map_location='cpu', weights_only=False)
    pos = {x: k for k, x in enumerate(tf['ids'])}; base = tf['base']
    KK = [pos[TR[i]['id']] for i in SUB]
    for i, k in zip(SUB, KK): assert base[k + 1] - base[k] == len(TR[i]['gen_ids']), ('teacher rows != trace length', i)
    T_IDS = [tf['top_ids'][base[k]:base[k + 1]].to(torch.int32).to(dev) for k in KK]; T_LP = [tf['top_lp'][base[k]:base[k + 1]].float().to(dev) for k in KK]; del tf
TOKS = [torch.tensor(t['gen_ids'], dtype=torch.int64, device=dev) for t in TS]
if DUMP:   # p155: teacher dumped through the SAME batched path as the plan cells (so fp32 state vs its own teacher is bitwise 0)
    BASE_ = torch.tensor(np.concatenate([[0], np.cumsum([len(t['gen_ids']) for t in TS])[:-1]]), dtype=torch.int64, device=dev)
    TIDS_CAT = torch.zeros(sum(len(t['gen_ids']) for t in TS), K, dtype=torch.int32, device=dev); TLP_CAT = torch.zeros(sum(len(t['gen_ids']) for t in TS), K, dtype=torch.float32, device=dev)
if not DUMP:   # p76: batched scoring tables (one gather per engine step instead of one set of tiny kernels per request)
    BASE_ = torch.tensor(np.concatenate([[0], np.cumsum([len(t['gen_ids']) for t in TS])[:-1]]), dtype=torch.int64, device=dev)
    TIDS_CAT = torch.cat(T_IDS); TLP_CAT = torch.cat(T_LP); TOKS_CAT = torch.cat(TOKS)
assert all(len(t['gen_ids']) >= NW for t in TS)
items = {x['id']: x for x in json.load(open(a.items))}
tok = AutoTokenizer.from_pretrained(a.model)
prompts = []
for t in TS:
    if 'prompt_ids' in items[t['id']]: ids = list(items[t['id']]['prompt_ids'])      # p44 RAW mode: no chat template, the prompt is the first n_in raw tokens of the window
    else: ids = tok(tok.apply_chat_template([{'role': 'user', 'content': items[t['id']]['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids
    assert len(ids) == t['n_in'], (t['id'], len(ids), t['n_in']); prompts.append(ids)
gens = [t['gen_ids'][:a.tmax] if a.tmax else t['gen_ids'] for t in TS]
full = [prompts[i] + gens[i] for i in range(nT)]
LMAX = max(len(g) for g in gens)
MML = (max(len(x) for x in full) + 8 + 1023) // 1024 * 1024
H = dict(ins=False, live=False, layout=None, done=[0] * nT, res=None, cnt=None, strideval=128, step=0, byid={}, calls=0, bnd=None)
WIN = 128

# ---------------------------------------------------------------------------------------------------------------- scheduler: prompt whole at step 0, then <= `stride` tokens / request / step,
# chunk edges forced onto the eviction rounds of generation (an eviction fires before the token with trace index j = B_b(P) + WIN + 128 k, k >= 0)
_ntws = Request.num_tokens_with_spec.fget; _ntok = Request.num_tokens.fget


def _cap(self, n):
    if H['ins']:
        ni = self.sampling_params.extra_args['n_in']; comp = self.num_computed_tokens
        if comp < ni: return ni
        if H['bnd'] is None: return min(n, comp + H['strideval'])   # p72: staggered admission -> chunking per request here, scheduler threshold stays 0
        if H['bnd'] is not None:
            B0 = H['bnd'][ni]; j = comp - ni
            nxt = B0 if j < B0 else B0 + ((j - B0) // 128 + 1) * 128
            return min(n, comp + min(H['strideval'], nxt - j))
    return n


Request.num_tokens_with_spec = property(lambda self: _cap(self, _ntws(self)))
Request.num_tokens = property(lambda self: _cap(self, _ntok(self)))
_sched = SS.Scheduler.schedule


def schedule(self, *sa, **sk):
    self.scheduler_config.long_prefill_token_threshold = 0
    H['step'] += 1; H['ins'] = H['live']
    try: out = _sched(self, *sa, **sk)
    finally: H['ins'] = False
    if H['step'] <= 3 or H['step'] % 200 == 0: print(f'[sched] step {H["step"]} thr {self.scheduler_config.long_prefill_token_threshold} total {out.total_num_scheduled_tokens} reqs {len(out.num_scheduled_tokens)}', flush=True)
    return out


SS.Scheduler.schedule = schedule
_sort = MR.sort_batch_req_ids


def sort_ids(num_tokens_per_req, draft_tokens, decode_query_len):
    r = _sort(num_tokens_per_req, draft_tokens, decode_query_len)
    H['layout'] = [(x, int(num_tokens_per_req[x])) for x in r]
    return r


MR.sort_batch_req_ids = sort_ids

# ---------------------------------------------------------------------------------------------------------------- eviction inside the chunked forward (replaces vllm113._step / _pre)
ET = E113.T; EE = E113.E; ES = E113.STATS
EV = dict(log=[], over=0, rows=0)


def _step7(md, nb, dev):
    """vllm113._step for chunked rows: every row is a prompt row (first step: P = C = e) or a chunk row of ql >= 1 trace tokens. Eviction fires before a chunk when c - P >= B_b + WIN
    (chunk edges are placed exactly there by the scheduler); compact length after the chunk = (evicted ? P + B_b : c) + ql; attention reads seq_lens = compact length."""
    qsl, sl, bt = md.query_start_loc, md.seq_lens, md.block_table
    R = sl.shape[0]
    if ET['C'] is None:
        ET['C'] = torch.zeros(nb, dtype=torch.int64, device=dev); ET['P'] = torch.zeros(nb, dtype=torch.int64, device=dev)
        ET['SLOT'] = torch.full((nb,), -1, dtype=torch.int64, device=dev)
    key = bt[:R, 0].long(); ql = (qsl[1:R + 1] - qsl[:R]).long(); e = sl[:R].long()
    slot = E113._gdn_slots(R)
    if slot is None: ES['no_gdn_steps'] = ES.get('no_gdn_steps', 0) + 1; slot = torch.full_like(key, -1)
    fresh = ET['P'][key] == 0
    ET['P'][key] = torch.where(fresh, e, ET['P'][key]); ET['C'][key] = torch.where(fresh, e - ql, ET['C'][key])
    ET['SLOT'][key] = slot
    cprev = ET['C'][key]; P = ET['P'][key]
    if EE['lut'] is not None:
        Bb = EE['lut'][P.clamp_max(EE['lut'].shape[0] - 1)]
        ev = (~fresh) & (cprev - P >= Bb + WIN)
        EV['over'] += int(((~fresh) & (cprev - P > Bb + WIN)).sum())
    else:
        Bb = torch.zeros_like(P); ev = torch.zeros_like(fresh)
    cnew = torch.where(ev, P + Bb, cprev) + ql
    ET['C'][key] = cnew
    nev = int(ev.sum()) if EE['lut'] is not None else 0
    md2 = dataclasses.replace(md, seq_lens=cnew.to(sl.dtype))
    ntok = int(qsl[R]); rowi = torch.repeat_interleave(torch.arange(R, device=dev), ql, output_size=ntok); jj = torch.arange(ntok, device=dev) - qsl[:R].long()[rowi]
    src = e[rowi] - ql[rowi] + jj; dst = cnew[rowi] - ql[rowi] + jj
    moving = bool((dst != src).any())
    keepq = (~fresh)[rowi] & (jj >= (ql[rowi] - EE['obs'])) & (slot[rowi] >= 0)
    qidx = torch.nonzero(keepq).flatten()
    st = dict(md2=md2, R=R, key=key, dec=(ql == 1) & ~fresh, e=e, cnew=cnew, cprev=cprev, P=P, Bb=Bb, slot=slot, ql=ql, qsl=qsl[:R].long(), nev=nev, rowi=rowi, src=src, dst=dst,
              moving=moving, qidx=qidx, evr=(torch.nonzero(ev).flatten().tolist() if nev else []))
    ES['steps'] += 1
    if nev:
        ES['evict_rounds'] += 1; ES['evict_rows'] += nev; EV['rows'] += nev
        if H['live']:
            jv = (e - ql - P)[ev]                                      # trace tokens consumed before this chunk = true start - n_in
            EV['log'] += [int(x) for x in jv.tolist()]
    ET['step'] = st
    return st


def _pre7(impl, query, kv_cache, md, nkv, D):
    l = impl._e111l
    K, V_ = V.kv_views(impl, kv_cache, nkv, D)
    st = _step7(md, K.shape[0], kv_cache.device) if (l == 0 or ET['step'] is None) else ET['step']
    bt = st['md2'].block_table; BS = K.shape[1]
    if 'ns' not in ET:
        assert not st['nev']; return st['md2']
    if l not in ET['ring']:
        ET['ring'][l] = torch.zeros(ET['ns'] + 1, EE['obs'], query.shape[1], D, dtype=query.dtype, device=query.device)
    if st['nev']: E113._evict_layer(kv_cache, K, V_, l, st, nkv, D)
    if st['moving']:
        rowi = st['rowi']; src = st['src']; dst = st['dst']
        sb = bt[rowi, src // BS].long(); so = src % BS; db = bt[rowi, dst // BS].long(); do = dst % BS
        K[db, do] = K[sb, so]; V_[db, do] = V_[sb, so]
    q = st['qidx']
    if q.numel():
        r = st['rowi'][q]; ET['ring'][l][st['slot'][r].clamp(0, ET['ring'][l].shape[0] - 2), st['dst'][q] % EE['obs']] = query[q]
    return st['md2']


import dataclasses
pass  # p8: stock vllm113 _step/_pre (LUT huge)

# ---------------------------------------------------------------------------------------------------------------- scoring
def rid2idx(rid):
    v = H['byid'].get(rid)
    if v is None:
        v = next(j for j in range(nT) if rid == f'sr{j}' or rid.startswith(f'sr{j}-')); H['byid'][rid] = v
    return v


PROF = dict(fwd_body=0.0, step=0.0, score=0.0)
SUBC = 1024
SUBK = 1 if DUMP else int(os.environ.get('P76_SUB', '5'))   # p76: score only trace positions t % SUBK == 0 (SUBK coprime to the 16-token chunk -> all chunk offsets sampled); teacher dump always scores every position
PF = dict(mode=0, L=0, cache=None, cc=0)   # mode 0 normal | 1 capture reference input of layer L (layers >= L skipped, no scoring) | 2 cell: layers < L skipped, layer L-1 returns the cached output


def install_pfx(model):
    root = model.language_model.model if hasattr(model, 'language_model') else model.model
    for m, ly in enumerate(root.layers):
        of_ = ly.forward

        def f(*a_, _m=m, _of=of_, **kw):
            md = PF['mode']
            if md == 0 or not H['live']: return _of(*a_, **kw)
            L = PF['L']; hs = kw['hidden_states']; rs = kw.get('residual')
            if md == 1:
                if _m == L: PF['cache'].append((hs.clone(), None if rs is None else rs.clone()))
                return _of(*a_, **kw) if _m < L else (hs, rs)
            if _m < L:
                if _m == 3: _of(*a_, **kw)                      # first attention layer keeps vllm113's per-step state (ET['step']) fresh
                if _m == L - 1:
                    c = PF['cache'][PF['cc'] - 1]; return c[0].clone(), (None if c[1] is None else c[1].clone())
                return hs, rs
            return _of(*a_, **kw)
        ly.forward = f


def install_score(model):
    of = model.forward

    def fwd(*args, **kw):
        if H['live']: PF['cc'] += 1
        _t0 = time.time(); h = of(*args, **kw)
        if H['live']: torch.cuda.synchronize(); PROF['fwd_body'] += time.time() - _t0
        lay = H['layout']; H['layout'] = None
        if a.state_only and H['live'] and lay is not None:
            for rid, n in lay: H['done'][rid2idx(rid)] += n
            return h
        if PF['mode'] == 1 and H['live'] and lay is not None:
            for rid, n in lay: H['done'][rid2idx(rid)] += n
            return h
        if not H['live'] or lay is None: return h
        hs = h[0] if isinstance(h, tuple) else h
        off = 0; H['calls'] += 1
        if True:
            rows, ii, tt = [], [], []
            for rid, n in lay:
                i = rid2idx(rid); s = H['done'][i]; H['done'][i] = s + n
                ni = len(prompts[i]); L = len(gens[i]); w0 = ni - 1
                lo = max(s, w0); hi = min(s + n, ni + L - 1)
                if a.noscore_whole: lo = max(lo, ni + L - NW - 1)
                if hi > lo:
                    t0 = lo - w0; t1 = hi - w0; first = -(-t0 // SUBK) * SUBK
                    for t in range(first, t1, SUBK): rows.append(off + (t + w0 - s)); ii.append(i); tt.append(t)
                off += n
            if rows:
                R = torch.tensor(rows, device=hs.device); I = torch.tensor(ii, device=hs.device); T = torch.tensor(tt, device=hs.device)
                for b0 in range(0, len(rows), SUBC):
                    r_, i_, t_ = R[b0:b0 + SUBC], I[b0:b0 + SUBC], T[b0:b0 + SUBC]
                    lg = model.compute_logits(hs[r_]).float(); lp = torch.log_softmax(lg, -1); fl = BASE_[i_] + t_
                    if DUMP:
                        tv, ti = lp.topk(K, -1); TIDS_CAT[fl] = ti.to(torch.int32); TLP_CAT[fl] = tv; H['cnt'][i_, t_] += 1; continue
                    ids = TIDS_CAT[fl].long(); Pm = TLP_CAT[fl].double().exp(); Q = lp.gather(1, ids).double().exp()
                    Pm = torch.cat([Pm, (1 - Pm.sum(1, keepdim=True)).clamp_min(0)], 1); Q = torch.cat([Q, (1 - Q.sum(1, keepdim=True)).clamp_min(0)], 1)
                    M = 0.5 * (Pm + Q)
                    jsd = 0.5 * (torch.special.xlogy(Pm, Pm) - torch.special.xlogy(Pm, M)).sum(1) + 0.5 * (torch.special.xlogy(Q, Q) - torch.special.xlogy(Q, M)).sum(1)
                    H['res'][0][i_, t_] = jsd.float(); H['res'][1][i_, t_] = -lp.gather(1, TOKS_CAT[fl][:, None])[:, 0]; H['res'][2][i_, t_] = lp.argmax(-1) == ids[:, 0]; H['cnt'][i_, t_] += 1
            return h
        off = 0
        for rid, n in lay:
            i = rid2idx(rid); s = H['done'][i]; H['done'][i] = s + n
            ni = len(prompts[i]); L = len(gens[i]); w0 = ni - 1                          # absolute position of the logits row that predicts trace token 0
            lo = max(s, w0); hi = min(s + n, ni + L - 1)
            if a.noscore_whole: lo = max(lo, ni + L - NW - 1)
            for a0 in range(lo, hi, SUBC):
                a1 = min(hi, a0 + SUBC)
                sel = hs[off + (a0 - s): off + (a1 - s)]
                ws = slice(a0 - w0, a1 - w0)
                if SUBK > 1 and not DUMP:
                    tt = torch.arange(a0 - w0, a1 - w0, device=sel.device); kp = (tt % SUBK) == 0
                    if not bool(kp.any()): continue
                    sel = sel[kp]; ws = tt[kp]
                lg = model.compute_logits(sel).float(); lp = torch.log_softmax(lg, -1)
                if DUMP:
                    tv, ti = lp.topk(K, -1); T_IDS[i][ws] = ti.to(torch.int32); T_LP[i][ws] = tv; H['cnt'][i, ws] += 1; continue
                ids = T_IDS[i][ws].long(); Pm = T_LP[i][ws].double().exp(); Q = lp.gather(1, ids).double().exp()
                Pm = torch.cat([Pm, (1 - Pm.sum(1, keepdim=True)).clamp_min(0)], 1); Q = torch.cat([Q, (1 - Q.sum(1, keepdim=True)).clamp_min(0)], 1)
                M = 0.5 * (Pm + Q)
                jsd = 0.5 * (torch.special.xlogy(Pm, Pm) - torch.special.xlogy(Pm, M)).sum(1) + 0.5 * (torch.special.xlogy(Q, Q) - torch.special.xlogy(Q, M)).sum(1)
                H['res'][0][i, ws] = jsd.float(); H['res'][1][i, ws] = -lp.gather(1, TOKS[i][ws][:, None])[:, 0]; H['res'][2][i, ws] = lp.argmax(-1) == ids[:, 0]; H['cnt'][i, ws] += 1
            off += n
        return h
    model.forward = fwd


print(f'[strided128-p69] dtype {os.environ.get("P69_DTYPE","bfloat16")} traces {nT} tokens {sum(len(x) for x in full)} MML {MML} cells {CELLS} strides {STRIDES}', flush=True)
llm = LLM(model=a.model, dtype=os.environ.get('P69_DTYPE', 'bfloat16'), max_model_len=MML, gpu_memory_utilization=a.util, max_num_seqs=max(nT, 8), max_num_batched_tokens=65536,
          enable_prefix_caching=False, enable_chunked_prefill=True, async_scheduling=False, mamba_ssm_cache_dtype='float32', seed=0,
          limit_mm_per_prompt={'image': 0, 'video': 0}, attention_backend='TRITON_ATTN', enforce_eager=True, additional_config={'gdn_prefill_backend': 'triton'})
eng = llm.llm_engine
llm.apply_model(lambda m: install_score(m))
if a.pfx: llm.apply_model(lambda m: install_pfx(m))
CK = set(int(x) for x in a.ckpt.split(',')); CUR = dict(tag=None, mode=None); DST = {}; STAT = {}; NCHK = dict(hook_rows=0, rows_seen=0)
import numpy as _np
WP = {}


def _steps(j, X):
    """per head: mean rounding step of the GGA fit of the stored state X [H, V, K] (torch float64 proxy: row factor rr = sqrt(mean|x| / w) over V (groups of 32 for 2-bit), column factor
    c0 = max_k |x / rr| / qmax, no fp16 rounding, no weighted LS refit); step = mean(rr) * mean(c0). NaN for 16 / 32-bit heads (width from the cell's plan, E158 --wplan)."""
    if not WP:
        d = torch.load(a.wplan, map_location='cpu'); keys = sorted(d['plan'])
        for jj, k in enumerate(keys): WP[jj] = (d['plan'][k][0].tolist(), d['plan'][k][1].double().cuda())
    bits, w = WP[j]; out = torch.full((X.shape[0],), float('nan'), dtype=torch.float64, device=X.device)
    xt = X.transpose(1, 2)                                                      # [H, K, V]
    for b in sorted(set(bits)):
        if b in (16, 32): continue
        hs = torch.tensor([h for h in range(len(bits)) if bits[h] == b], device=X.device); x = xt[hs]; wb = w[hs]
        if b == 2:
            mg = x.abs().reshape(x.shape[0], x.shape[1], x.shape[2] // 32, 32).mean(3); rr = (mg.clamp_min(1e-20) / wb[:, :, None]).sqrt().repeat_interleave(32, 2); qm = 3.0
        else:
            rr = (x.abs().mean(2).clamp_min(1e-20) / wb).sqrt()[:, :, None].expand_as(x); qm = float((1 << (b - 1)) - 1)
        c0 = (x / rr).abs().amax(1) / qm
        out[hs] = rr.mean((1, 2)) * c0.mean(1)
    return out


def _hook(j, md, ssm):
    if not ((a.state_only or a.stat) and H['live']) or H['layout'] is None or CUR['mode'] is None: return
    sl = md.non_spec_state_indices_tensor; lay = H['layout']
    assert sl.shape[0] == len(lay), (sl.shape, len(lay))
    sel = []
    for r, (rid, n) in enumerate(lay):
        i = rid2idx(rid); rel = H['done'][i] + n - len(prompts[i])
        if rel in CK and rel <= len(gens[i]): sel.append((r, i, rel))
    if not sel: return
    NCHK['hook_rows'] += len(sel)
    for r, i, rel in sel:
        x = ssm[int(sl[r])].detach().clone()
        if CUR['mode'] == 'dump':
            DST.setdefault((i, rel), {})[j] = x.cpu()
            if len(DST[(i, rel)]) == 24:
                _np.save(f'{a.dumpdir}/s_{i}_{rel}.npy', _np.stack([DST[(i, rel)][k].numpy() for k in range(24)])); del DST[(i, rel)]
        y = (_np.load(f'{a.refdir}/s_{i}_{rel}.npy', mmap_mode='r')[j] if CUR['mode'] == 'cmp' else None)
        if y is not None:
            y = torch.from_numpy(_np.ascontiguousarray(y)).to(x.device).double(); xd = x.double()
            nx = xd.flatten(1).norm(dim=1); ny = y.flatten(1).norm(dim=1); dxy = (xd * y).flatten(1).sum(1); c = dxy / ny ** 2
            res = (xd - c[:, None, None] * y).flatten(1).norm(dim=1)
            sx, sy = _steps(j, xd), _steps(j, y)
            STAT.setdefault(CUR['tag'], {})[(i, rel, j)] = torch.stack([nx, ny, c, res / nx, res / ny, sx, sy], 1).cpu().numpy()
        else:
            xd = x.double(); STAT.setdefault(CUR['tag'], {})[(i, rel, j)] = _np.stack([xd.flatten(1).norm(dim=1).cpu().numpy()] * 2 + [_np.ones(32), _np.zeros(32), _np.zeros(32), _np.zeros(32), _np.zeros(32)], 1)
fq125.S['hook'] = _hook
print('[strided128-p8] model loaded', f'{time.time() - T_PROC:.0f}s', flush=True)
FIXLUT = None
SWP = dict(real=None, done=False)


def set_cell(arm, M, noev, d, tag):
    if arm == 'A0':
        T = [1 << 28] * 3; plan = f'{a.plans}/plan_ALL32f.pt'; sch = None; noev = True
    else:
        sch = mksched(arm, M, d, tag); T = sch.T
        if os.environ.get('P68_NOKV') == '1': T = [1 << 28] * 3   # p68: KV never quantized (= A0 KV path), only the cell's state plan acts
        if arm == 'PLAN':
            r = PRUNS[d][tag]
            plan = f'{a.plans}/plan_ALL32f.pt' if r['state'] == 'fp32' else (f'{d}/{r["s32"]}' if r.get('s32') else f'{a.plans}/plan_{r["state"]}.pt')
        else: plan = f'{a.plans}/plan_ALL32f.pt' if arm == 'PK' else f'{a.plans}/plan_{arm}.pt'
    if not PLANMODE:
        for l in range(8): V.PK['T'][str(l)] = list(T)
    elif sch is not None:
        W = sch.W; vllm121.MIX['W'] = W; vllm121.MIX['QM'] = (2.0 ** torch.tensor(W, dtype=torch.float32) - 1.0).cuda().contiguous()
    if True: H['bnd'] = None   # p8: never evict (LUT stays huge)
    else:
        EE['lut'] = torch.tensor([sch.Bb(P) if sch.Bb(P) >= 128 else 128 for P in range(2048)], dtype=torch.int64, device='cuda')
        H['bnd'] = {len(p_): int(EE['lut'][len(p_)]) + WIN for p_ in prompts}
    # p8: no eviction tables to reset
    ET['step'] = None
    fq125.S['q'].clear(); fq125.S['sh'].clear(); fq125.S['shmap'].clear(); fq125.S['clip'].clear(); fq125.S['ym'] = 0
    if a.sw: SWP['real'] = plan; plan = f'{a.plans}/plan_ALL32f.pt'
    fq125.load_plan(plan); fq125.S['lay'].clear()
    return T, sch


def expected_evictions():
    if H['bnd'] is None: return {}
    ex = {}
    for i in range(nT):
        B0 = H['bnd'][len(prompts[i])]; j = B0
        while j < len(gens[i]): ex[j] = ex.get(j, 0) + 1; j += 128
    return ex


def run(cell, stride, ci=0):
    arm, M, noev, d, tag = cell
    T, sch = set_cell(arm, M, noev, d, tag)
    CUR['tag'] = tag + (f'_y{YMS[ci]}' if a.ymodes else ''); CUR['mode'] = ('dump' if tag in a.dump_tags.split(',') else 'cmp') if a.state_only else ('cmp' if a.stat else None); SWP['done'] = not a.sw
    name = f'{arm}_{tag}' if arm == 'PLAN' else arm
    tg = f'{name}_m{M}{"_noev" if noev else ""}_s{stride}' + (f'_y{YMS[ci]}_sw{a.sw}' if a.ymodes else '')
    H['res'] = (torch.zeros(nT, LMAX, dtype=torch.float32, device=dev), torch.zeros(nT, LMAX, dtype=torch.float32, device=dev), torch.zeros(nT, LMAX, dtype=torch.bool, device=dev))
    H['cnt'] = torch.zeros(nT, LMAX, dtype=torch.int32, device=dev); H['done'] = [0] * nT; H['step'] = 0; H['strideval'] = stride; H['byid'] = {}; H['calls'] = 0; PF['cc'] = 0
    EV['log'] = []; EV['over'] = 0; EV['rows'] = 0; ev0 = ES['evict_rows']
    pre0 = len(V.PREEMPTED); torch.cuda.synchronize(); t0 = time.time(); H['live'] = True; nst = 0
    _cp = None
    if os.environ.get('P76_CPROF') == '1' and PF['mode'] == 2:
        import cProfile; _cp = cProfile.Profile(); _cp.enable()
    pend = sorted(range(nT), key=lambda i: -len(full[i])); used = 0; act = set()
    while pend or act:
        while pend and (used + len(full[pend[0]]) <= a.kvtok or not act):    # admission control: sum of final lengths of running rows <= kvtok (no preemption)
            i = pend.pop(0); used += len(full[i]); act.add(i)
            eng.add_request(f'sr{i}', TokensPrompt(prompt_token_ids=full[i]), SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True, detokenize=False, extra_args=dict(n_in=len(prompts[i]))))
        _t0 = time.time(); outs = eng.step(); PROF['step'] += time.time() - _t0; nst += 1
        if not SWP['done'] and all(H['done'][i] - len(prompts[i]) >= a.sw for i in range(nT)):
            assert all(H['done'][i] - len(prompts[i]) == a.sw for i in range(nT)), ('switch rows not aligned', [H['done'][i] - len(prompts[i]) for i in range(nT)])
            fq125.load_plan(SWP['real']); fq125.S['lay'].clear(); fq125.S['ym'] = YMS[ci]; SWP['done'] = True
            print(f'[p158] switch at {a.sw}: plan {SWP["real"]} ymode {fq125.S["ym"]} step {H["step"]}', flush=True)
        for o in outs:
            if o.finished: i = rid2idx(o.request_id); used -= len(full[i]); act.discard(i)
        if not outs and not eng.has_unfinished_requests() and (act or pend): raise RuntimeError('engine idle')
    torch.cuda.synchronize(); sec = time.time() - t0; H['live'] = False
    if _cp is not None:
        _cp.disable(); import pstats, io; _o = io.StringIO(); pstats.Stats(_cp, stream=_o).sort_stats('tottime').print_stats(22); print('[p76-cprof]\n' + _o.getvalue()[:6000], flush=True)
    print('[p76-prof] sec %.1f eng.step total %.1f of which model.forward(body, no scoring) %.1f' % (sec, PROF['step'], PROF['fwd_body']), flush=True); PROF.update(fwd_body=0.0, step=0.0)
    if a.state_only:
        os.makedirs(a.out, exist_ok=True); ST = STAT[CUR['tag']]; keys = sorted(ST); A = _np.stack([ST[k] for k in keys])
        _np.savez_compressed(f'{a.out}/stat_{CUR["tag"]}.npz', key=_np.array(keys), val=A, lens=_np.array([len(g) for g in gens]), ids=_np.array([t['id'] for t in TS]), nin=_np.array([len(p_) for p_ in prompts]))
        print(f'[p157] {tag} sec {sec:.1f} rows {len(keys)} hook_rows {NCHK["hook_rows"]} bad_done {sum(H["done"][i] != len(full[i]) for i in range(nT))}', flush=True); return
    if PF['mode'] == 1: print(f'[p69f] captured layer {PF["L"]} calls {PF["cc"]} in {sec:.1f}s', flush=True); return
    assert all(H['done'][i] == len(full[i]) for i in range(nT)), 'a trace was not fully fed'
    if a.stat:
        os.makedirs(a.out, exist_ok=True); ST = STAT[CUR['tag']]; keys = sorted(ST); A_ = _np.stack([ST[k] for k in keys])
        cl = _np.stack([fq125.S['clip'][jj].cpu().numpy() for jj in sorted(fq125.S['clip'])]) if fq125.S['clip'] else _np.zeros(0)
        _np.savez_compressed(f'{a.out}/stat_{CUR["tag"]}.npz', key=_np.array(keys), val=A_, lens=_np.array([len(g) for g in gens]), ids=_np.array([t['id'] for t in TS]), nin=_np.array([len(p_) for p_ in prompts]), clip=cl, sw=a.sw)
        print(f'[p158] {CUR["tag"]} stat rows {len(keys)} clip share {float(cl[...,0].sum() / max(cl[...,1].sum(), 1)) if cl.size else 0.0:.3e}', flush=True)
    cnt = H['cnt'].cpu(); jsd = H['res'][0].cpu().numpy(); nll = H['res'][1].cpu().numpy(); t1 = H['res'][2].cpu().numpy()
    Ls = [len(g) for g in gens]; lo_w = 0 if not a.noscore_whole else None
    bad = 0
    for i in range(nT):
        c = cnt[i, :Ls[i]] if not a.noscore_whole else cnt[i, Ls[i] - NW:Ls[i]]
        if SUBK > 1 and not DUMP: c = c[(np.arange(len(c)) + (0 if not a.noscore_whole else Ls[i] - NW)) % SUBK == 0]
        bad += int((c != 1).sum())
    MK = [(np.arange(Ls[i]) % SUBK == 0) if (SUBK > 1 and not DUMP) else np.ones(Ls[i], bool) for i in range(nT)]
    pm_ = lambda arr, i, lo_=0: arr[i, lo_:Ls[i]][MK[i][lo_:]].mean()
    l512 = np.array([pm_(jsd, i, Ls[i] - NW) for i in range(nT)])
    whole = np.array([pm_(jsd, i) for i in range(nT)]) if not a.noscore_whole else None
    t1_512 = float(np.mean([pm_(t1.astype(np.float32), i, Ls[i] - NW) for i in range(nT)])); nll512 = float(np.mean([pm_(nll, i, Ls[i] - NW) for i in range(nT)]))
    exp = expected_evictions(); got = {}
    for j in EV['log']: got[j] = got.get(j, 0) + 1
    info = dict(id=tg, arm=arm, tag=tag, M=M, noev=noev, stride=stride, sec=sec, steps=nst, n=nT, nwin=NW, tokens=sum(len(x) for x in full), last512=float(l512.mean()), per_item=l512.tolist(),
                whole=None if whole is None else float(whole.mean()), per_item_whole=None if whole is None else whole.tolist(), top1_512=t1_512, nll512=nll512, count_not_one=bad, preempted=len(V.PREEMPTED) - pre0,
                T=T, evict_rows=ES['evict_rows'] - ev0, evict_expected=sum(exp.values()), evict_match=(got == exp), over_chunks=EV['over'], first_evict_j=sorted(got)[:3], proc_sec=time.time() - T_PROC,
                gpu=torch.cuda.get_device_name(), over_rows=getattr(vllm121, 'STATS', {}).get('over_rows'))
    if DUMP:
        ok = all(int((H['cnt'][i, :Ls[i]] != 1).sum()) == 0 for i in range(nT)); assert ok, 'teacher rows not all written once'
        base_ = [0]
        for i in range(nT): base_.append(base_[-1] + Ls[i])
        torch.save(dict(ids=[t['id'] for t in TS], base=base_, top_ids=TIDS_CAT.cpu(), top_lp=TLP_CAT.cpu(), K=K, src=a.model, note='D-123/D-124 chunked stride-%d forward, model=%s' % (stride, a.model)), a.dump_teacher)
        print('[strided128-p8] teacher written', a.dump_teacher, flush=True); return
    os.makedirs(a.out, exist_ok=True); json.dump(info, open(f'{a.out}/{tg}.json', 'w'))
    if a.keep: np.savez_compressed(f'{a.out}/{tg}.npz', jsd=jsd.astype(np.float32), nll=nll.astype(np.float32), top1=t1, lens=np.array(Ls), sub=SUBK, ids=np.array([t['id'] for t in TS]))
    print(f'[strided128-p8] {tg} last512 {info["last512"]:.6e} whole {info["whole"]} sec {sec:.1f} steps {nst} bad {bad} pre {info["preempted"]} T {T} evict {info["evict_rows"]}/{info["evict_expected"]} match {info["evict_match"]} over {EV["over"]} top1 {t1_512:.4f}', flush=True)


for stride in STRIDES:
    if not a.pfx:
        for ci, cell in enumerate(CELLS): run(cell, stride, ci)
        continue
    cur = None
    for cell in CELLS:
        j = int(cell[4].split('_')[1]); iL = j + j // 3          # GDN layer j -> model layer index
        if j != cur:
            PF.update(mode=0, cache=None); torch.cuda.empty_cache()
            if iL > 0:
                PF.update(mode=1, L=iL, cache=[]); run(('A0', 0, True, None, None), stride); PF['mode'] = 2
            cur = j
        run(cell, stride)
    PF.update(mode=0, cache=None)
print('[p68] fq125 STATS', fq125.STATS, flush=True)
print('[strided128-p8] done', f'{time.time() - T_PROC:.0f}s', flush=True)
