"""E-0126 p3: COPY of E-0125 jsd125.py + --kv K4 | K2 | MIX (--kvplan <json W [8][4][2]>) and --state-bytes (a state plan not in sched121.FIXED,
e.g. the E-0124 / E-0121 joint plan J128L16), as E-0124 jsd124 / run121. Used for the vLLM teacher-forced reference of E-0126 top-1.
E-0125 docstring: E-0125 p1: COPY of E-0118 jsd118.py with (1) --kv PK | K3 (K3 = vllm121 static uniform 3-bit map + sched121, as run121 --kv K3), all arms
through vllm121.install (= the E-0121 runner path); (2) env E125_FQ=1: the --s32 plan runs on fq125 instead of vllm111 codec + s32_118.
(3) --items path. Everything else (forcing, logits hook, JSD math, outputs) unchanged.
E-0118 docstring: E-0118 p6: teacher-forced per-token JSD through the REAL cache path (run118's arms: PK schedule + SnapKV-D fallback at B_b, state plan
from token 0) along the A0 traces (bf16 KV + fp32 state, k 0, screening rows; p6/traces118p6.json).
Forcing: vLLM 0.35 trace replay (LLM(enable_trace_replay=True), SamplingParams.trace_decode_token_ids = the A0 trace, ignore_eos,
  max_tokens = trace length): every generated position is a normal decode step of the arm's cache path; the sampled token is overwritten
  by the trace token (the engine's own kernel, step = total_len - prompt_len).
Logits: Sampler.__call__ is wrapped (class level, before LLM()); BEFORE the original sampler runs, the raw logits [num_reqs, V] are read
  (not modified): row -> request slot (input_batch.idx_mapping) -> this trace's flat offset; position = total_len - prompt_len (the same
  index the replay kernel uses). Everything stays on the GPU (no per-step host sync); each flat position's write count must end == 1.
Modes:
  --teacher: store the arm's top-K log-probs (K = 128, fp32 log_softmax of the raw logits, T = 1) + the trace token's log-prob, per position.
  student (--teacher-file F): per position, JSD (nats) between the teacher and this arm on K + 1 bins (the teacher's top-K tokens + one bin
  for all other tokens; a coarsening, so <= the full-vocabulary JSD) + this arm's NLL of the trace token + top-1 agreement with the teacher.
Batch: all traces at once (max-seqs >= #traces), same order every run, forced lengths -> the batch composition of every step is identical in
  every run (no batch-shape noise between teacher and student).
Timing: wall-clock per engine step with the leading generated position -> seconds to reach positions 512 / 2,048 / 4,096 / 8,192 / end.
  python jsd118.py --arm A0|PK|SPK|PKref [--mb M] [--s32 plan --sched-arm X] --traces F (--teacher | --teacher-file F) --out F.pt
                   [--n N] [--tmax T] [--util U]"""
import argparse, json, os, sys, time
T_PROC = time.time()
os.environ.setdefault('VLLM_ENABLE_V1_MULTIPROCESSING', '0'); os.environ.setdefault('VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE', '0')
p = argparse.ArgumentParser()
p.add_argument('--arm', required=True, choices=['A0', 'PK', 'SPK', 'PKref']); p.add_argument('--mb', type=float, default=0); p.add_argument('--s32', default=''); p.add_argument('--sched-arm', default='')
p.add_argument('--traces', required=True); p.add_argument('--teacher', action='store_true'); p.add_argument('--teacher-file', default=''); p.add_argument('--out', required=True)
p.add_argument('--n', type=int, default=0); p.add_argument('--tmax', type=int, default=0); p.add_argument('--K', type=int, default=128)
p.add_argument('--util', type=float, default=0.75); p.add_argument('--res', default='/SSD/actquant_rloop/E-0125/code/reservation.json')
p.add_argument('--kv', default='PK', choices=['PK', 'K4', 'K3', 'K2', 'MIX']); p.add_argument('--kvplan', default=''); p.add_argument('--state-bytes', type=int, default=0); p.add_argument('--items', default='/SSD/actquant_rloop/E-0118/items/pilot118.json')
p.add_argument('--model', default='/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16'); p.add_argument('--attn', default='TRITON_ATTN')
a = p.parse_args()
assert a.teacher != bool(a.teacher_file)
os.environ['E111_LSTAR'] = '0'
import sched121
FQ = os.environ.get('E125_FQ', '0') == '1'
SCH = None; SARM = a.sched_arm or ('SPK' if a.arm == 'SPK' else 'PK')
if a.arm != 'A0':
    MODEL = json.load(open(a.res))['model']
    if a.kv == 'PK':
        SCH = sched121.Sched(MODEL, 'PK', SARM, a.mb * 1e6)
        os.environ['E111_PK'] = json.dumps(dict(bits=[8, 4, 2], T={str(l): SCH.T for l in range(8)}))
    else:
        fixed = None
        if SARM not in sched121.FIXED:
            assert a.state_bytes > 0, 'a new state plan needs --state-bytes'; fixed = a.state_bytes + sched121.S118.SCR + sched121.S118.CONV
        W = json.load(open(a.kvplan))['W'] if a.kv == 'MIX' else sched121.uniform(int(a.kv[1]))
        SCH = sched121.Sched(MODEL, 'static', SARM, a.mb * 1e6, W=W, fixed=fixed)
    SCH.arm = SARM
import vllm111
if a.arm == 'A0': vllm111.install('A0')
elif a.arm == 'PKref': vllm111.install('PK')
import torch
if a.arm in ('PK', 'SPK'):
    LUT = torch.tensor([SCH.Bb(P) if SCH.Bb(P) >= 128 else 128 for P in range(2048)], dtype=torch.int64, device='cuda')
    if a.s32 and not FQ:
        import s32_118; kd = f'{os.path.dirname(a.out)}/e67_{os.path.basename(a.out)[:-3]}'; os.makedirs(f'{kd}/results', exist_ok=True)
        s32_118.kernel_plan(a.s32, f'{kd}/results/gga_plan.pt'); vllm111.E67 = kd; s32_118.capture()
    STATE = 'SPK' if (a.arm == 'SPK' and not FQ) else None
    import vllm121; vllm121.install('PK' if a.kv == 'PK' else 'M', STATE, LUT, W=None if a.kv == 'PK' else SCH.W)
    if a.s32 and FQ: import fq125; fq125.install(a.s32)
    elif a.s32: s32_118.install(a.s32)
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt
from transformers import AutoTokenizer
import vllm.v1.worker.gpu.sample.sampler as SM

TR = json.load(open(a.traces))
if a.n: TR = TR[:a.n]
if a.tmax: TR = [dict(t, gen_ids=t['gen_ids'][:a.tmax]) for t in TR]
items = {x['id']: x for x in json.load(open(a.items))}
tok = AutoTokenizer.from_pretrained(a.model)
lens = [len(t['gen_ids']) for t in TR]; base = [0]
for n_ in lens: base.append(base[-1] + n_)
N = base[-1]; dev = torch.device('cuda'); K = a.K
TTOK = torch.tensor([g for t in TR for g in t['gen_ids']] + [0], dtype=torch.int64, device=dev)   # flat trace tokens (+ 1 sink row)
H = dict(live=False, base_np=None, base=None, len=None, dirty=False, calls=0)
CNT = torch.zeros(N + 1, dtype=torch.int32, device=dev)
if a.teacher:
    T_IDS = torch.zeros(N + 1, K, dtype=torch.int32, device=dev); T_LP = torch.zeros(N + 1, K, dtype=torch.float32, device=dev)
    T_TOKLP = torch.zeros(N + 1, dtype=torch.float32, device=dev)
else:
    tf = torch.load(a.teacher_file, map_location='cpu', weights_only=False)
    assert tf['N'] == N and tf['lens'] == lens and tf['ids'] == [t['id'] for t in TR], 'teacher file does not match these traces'
    T_IDS = torch.cat([tf['top_ids'].to(torch.int64), torch.zeros(1, K, dtype=torch.int64)]).to(dev)
    T_LP = torch.cat([tf['top_lp'].double(), torch.full((1, K), -50.0, dtype=torch.float64)]).to(dev); del tf
    O_JSD = torch.zeros(N + 1, dtype=torch.float64, device=dev); O_NLL = torch.zeros(N + 1, dtype=torch.float32, device=dev)
    O_TOP1 = torch.zeros(N + 1, dtype=torch.bool, device=dev)

_add, _call = SM.Sampler.add_request, SM.Sampler.__call__


def add_request(self, req_idx, sp):
    _add(self, req_idx, sp)
    if H['base_np'] is None:
        H['base_np'] = torch.full((self.req_states.max_num_reqs,), -1, dtype=torch.int64); H['len_np'] = torch.zeros_like(H['base_np'])
    ea = sp.extra_args or {}
    H['base_np'][req_idx] = ea.get('p6_base', -1); H['len_np'][req_idx] = ea.get('p6_len', 0); H['dirty'] = True


def call(self, logits, input_batch):
    if H['live'] and input_batch.num_reqs > 0:
        if H['dirty']: H['base'] = H['base_np'].to(dev); H['len'] = H['len_np'].to(dev); H['dirty'] = False
        idx0 = input_batch.idx_mapping.long(); assert logits.shape[0] == idx0.shape[0], (logits.shape, idx0.shape)
        idx = idx0.clamp_min(0); rs = self.req_states                   # padding rows (idx < 0, if any) go to the sink row
        st = (rs.total_len.gpu[idx].long() - rs.prompt_len.gpu[idx].long())
        b = H['base'][idx]; L = H['len'][idx]
        ok = (idx0 >= 0) & (b >= 0) & (st >= 0) & (st < L)
        flat = torch.where(ok, b + st, torch.full_like(st, N))
        lp = torch.log_softmax(logits.float(), dim=-1)
        tk = TTOK[flat]
        tlp = lp.gather(1, tk[:, None])[:, 0]
        if a.teacher:
            v, i = lp.topk(K, dim=-1)
            T_IDS[flat] = i.int(); T_LP[flat] = v; T_TOKLP[flat] = tlp
        else:
            ids = T_IDS[flat]; P = T_LP[flat].exp(); Q = lp.gather(1, ids).double().exp()
            P = torch.cat([P, (1 - P.sum(1, keepdim=True)).clamp_min(0)], 1); Q = torch.cat([Q, (1 - Q.sum(1, keepdim=True)).clamp_min(0)], 1)
            M = 0.5 * (P + Q)
            j = 0.5 * (torch.special.xlogy(P, P) - torch.special.xlogy(P, M)).sum(1) + 0.5 * (torch.special.xlogy(Q, Q) - torch.special.xlogy(Q, M)).sum(1)
            O_JSD[flat] = j; O_NLL[flat] = -tlp; O_TOP1[flat] = lp.argmax(-1) == ids[:, 0]
        CNT.index_add_(0, flat, torch.ones_like(flat, dtype=torch.int32))
        H['calls'] += 1
    return _call(self, logits, input_batch)


SM.Sampler.add_request = add_request; SM.Sampler.__call__ = call

jobs = []
for j, t in enumerate(TR):
    x = items[t['id']]
    ids = tok(tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids
    assert len(ids) == t['n_in'], (t['id'], len(ids), t['n_in'])
    sp = SamplingParams(temperature=0.0, max_tokens=lens[j], ignore_eos=True, stop_token_ids=[], seed=j, skip_special_tokens=False, detokenize=False,
                        trace_decode_token_ids=[int(g) for g in t['gen_ids']], extra_args=dict(p6_base=base[j], p6_len=lens[j]))
    jobs.append((j, ids, sp))
MML = (max(len(ids) + sp.max_tokens for _, ids, sp in jobs) + 16 + 1023) // 1024 * 1024
print(f'[jsd126] kv {a.kv} fq {FQ} arm {a.arm} mb {a.mb} s32 {a.s32} sched {SCH.arm if SCH else None} T {SCH.T if SCH else None} teacher {a.teacher} traces {len(TR)} N {N} MML {MML}', flush=True)
llm = LLM(model=a.model, dtype='bfloat16', max_model_len=MML, gpu_memory_utilization=a.util, max_num_seqs=max(len(jobs), 8), max_num_batched_tokens=MML,
          enable_prefix_caching=False, enable_chunked_prefill=False, mamba_ssm_cache_dtype='float32', seed=0, enable_trace_replay=True,
          limit_mm_per_prompt={'image': 0, 'video': 0}, attention_backend=a.attn, compilation_config={'cudagraph_mode': 'PIECEWISE'})
if a.s32 and not FQ: __import__('s32_118').S['live'] = True
H['live'] = True
eng = llm.llm_engine; byid = {}
for j, ids, sp in jobs:
    eng.add_request(f'p6r{j}', TokensPrompt(prompt_token_ids=ids), sp); byid[f'p6r{j}'] = j
def key(rid):
    if rid in byid: return rid
    return next(k for k in byid if rid.startswith(k + '-') or k.startswith(rid + '-'))
t0 = time.time(); done_n = 0; cur = {}; tl = []; mism = []; fin = {}
while done_n < len(jobs):
    outs_ = eng.step()
    if not outs_ and not eng.has_unfinished_requests(): raise RuntimeError('engine idle')
    for o in outs_:
        cur[o.request_id] = len(o.outputs[0].token_ids)
        if not o.finished: continue
        j = byid[key(o.request_id)]; done_n += 1; g = list(o.outputs[0].token_ids); fin[j] = round(time.time() - t0, 2)
        if g != TR[j]['gen_ids']: mism.append((TR[j]['id'], len(g), next((i for i, (u, v) in enumerate(zip(g, TR[j]['gen_ids'])) if u != v), None)))
    tl.append((round(time.time() - t0, 3), max(cur.values()) if cur else 0))
    if len(tl) % 2000 == 0: print(f'[jsd118] {tl[-1][0]:.0f}s lead {tl[-1][1]} finished {done_n}/{len(jobs)} calls {H["calls"]}', flush=True)
torch.cuda.synchronize(); sec = time.time() - t0
c = CNT[:N].cpu(); bad = int((c != 1).sum())
pre = len(vllm111.PREEMPTED)
st = dict(arm=a.arm, mb=a.mb, s32_plan=a.s32 or None, sched_arm=SCH.arm if SCH else None, T=SCH.T if SCH else None, M=int(a.mb * 1e6), N=N, n=len(TR), sec=sec, calls=H['calls'],
          proc_sec=time.time() - T_PROC, count_not_one=bad, sink_writes=int(CNT[N]), token_mismatch=mism[:20], n_token_mismatch=len(mism), preempted=pre, gpu=torch.cuda.get_device_name(),
          stats=dict(vllm111.STATS), e113=__import__('vllm113').STATS if a.arm in ('PK', 'SPK') else None, v121=__import__('vllm121').STATS if a.arm in ('PK', 'SPK') else None, kv=a.kv, fq=FQ, fq_stats=__import__('fq125').STATS if FQ else None,
          s32=__import__('s32_118').STATS if (a.s32 and not FQ) else None, finish_sec=fin,
          reach={str(s): next((t for t, l in tl if l >= s), None) for s in (512, 2048, 4096, 8192)}, timeline=tl[::max(1, len(tl) // 4000)])
if SCH is not None: st['sim'] = [SCH.simulate(t['n_in'], len(t['gen_ids'])) for t in TR]
out = dict(ids=[t['id'] for t in TR], lens=lens, base=base, N=N, info=st)
if a.teacher:
    out.update(top_ids=T_IDS[:N].cpu(), top_lp=T_LP[:N].cpu(), tok_lp=T_TOKLP[:N].cpu())
    tm = (1 - T_LP[:N].double().exp().sum(1)).clamp_min(0); st['tail_mass_mean'] = float(tm.mean()); st['tail_mass_p99'] = float(tm.quantile(0.99)) if N < 2 ** 24 else None
    rk = (T_IDS[:N].long() == TTOK[:N, None]).int().argmax(1); inK = (T_IDS[:N].long() == TTOK[:N, None]).any(1)
    st['trace_tok_in_topK'] = float(inK.float().mean()); st['trace_tok_rank_le20'] = float(((rk < 20) & inK).float().mean()); st['trace_nll_mean'] = float(-T_TOKLP[:N].double().mean())
else:
    out.update(jsd=O_JSD[:N].cpu(), nll=O_NLL[:N].cpu(), top1=O_TOP1[:N].cpu())
    st['jsd_mean'] = float(O_JSD[:N].mean()); st['nll_mean'] = float(O_NLL[:N].double().mean()); st['top1_mean'] = float(O_TOP1[:N].float().mean())
import numpy as np                                                             # numpy + json copies for the login node (no torch there)
arr = {k: out[k].numpy() for k in (('tok_lp',) if a.teacher else ('jsd', 'nll', 'top1'))}
with open(a.out[:-3] + '.npz.tmp', 'wb') as fh: np.savez(fh, **arr)
os.replace(a.out[:-3] + '.npz.tmp', a.out[:-3] + '.npz')
json.dump(dict(ids=out['ids'], lens=lens, base=base, N=N, info=st), open(a.out[:-3] + '.json.tmp', 'w'), default=str); os.replace(a.out[:-3] + '.json.tmp', a.out[:-3] + '.json')
torch.save(out, a.out + '.tmp'); os.replace(a.out + '.tmp', a.out)                # atomic, written last: chains skip cells whose .pt exists
print('[jsd118] done', json.dumps({k: v for k, v in st.items() if k not in ('timeline', 'finish_sec', 'sim')}), flush=True)
if bad or mism or pre or int(CNT[N]) < 0: sys.exit(3)
