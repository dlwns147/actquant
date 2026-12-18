"""E-0147 p2: teacher-forced replay of E-0145 windows (wikitext-2, E-0144 starts; prompt = first P tokens, rest forced) through the deployed vLLM path
(K3 KV in place, fq125 GGA+PW state plan, W4 weights), logging post-sampler top-20/top-p 0.95 distributions (as run146) and the md5 of every K3-coded group payload.
--mode rec: save payloads (plan A); norm: only hashes; fix: after each K3 coding overwrite the group with the payload saved by rec (plan A's)."""
import argparse, json, os, sys, time, hashlib
os.environ.setdefault('VLLM_ENABLE_V1_MULTIPROCESSING', '0'); os.environ.setdefault('VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE', '0')
p = argparse.ArgumentParser()
p.add_argument('--plan', required=True); p.add_argument('--tag', required=True); p.add_argument('--seed', type=int, required=True)
p.add_argument('--win', default='0:32'); p.add_argument('--P', type=int, default=2048); p.add_argument('--mode', default='norm'); p.add_argument('--pay', default='')
p.add_argument('--len', type=int, default=16384); p.add_argument('--max-seqs', type=int, default=32); p.add_argument('--util', type=float, default=0.85)
a = p.parse_args()
os.environ['E111_LSTAR'] = '0'
RT = '/SSD/actquant_rloop/E-0128'; X = '/SSD/actquant_rloop/E-0152'
MODEL_DIR = '/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16'
import numpy as np
import sched121
MODEL = json.load(open(f'{RT}/code125/reservation.json'))['model']
SCH = sched121.Sched(MODEL, 'static', 'DB7', 1e4 * 1e6, W=sched121.uniform(3), fixed=6998368 + sched121.S118.SCR + sched121.S118.CONV)
import vllm111
import torch
import vllm121
vllm121.install('M', None, None, W=SCH.W)
import fq125
fq125.install(a.plan)
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt
w0, w1 = map(int, a.win.split(':'))
IDS = np.load(f'{X}/ids/docs.npy'); P = a.P; G = vllm111.KVG
jobs = []
for w in range(w0, w1):
    t = IDS[w].tolist()[:a.len]
    sp = SamplingParams(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, max_tokens=len(t) - P, seed=1000 + w, skip_special_tokens=False, detokenize=False, trace_decode_token_ids=t[P:])
    jobs.append((w, t[:P], sp))
byid = {f'e147r{w:03d}': (w, ids, sp) for w, ids, sp in jobs}
LOG = {b: [] for b in byid}; HASH = {b: {} for b in byid}; PAYLOAD = {b: {} for b in byid}
FIXSRC = torch.load(a.pay, map_location='cpu') if a.mode == 'fix' else None
ROWS = []; NOV = dict(coded=0, overwritten=0, mismatch_vs_src=0)
import vllm.v1.worker.gpu.model_runner as MR
opi = MR.GPUModelRunner.prepare_inputs
def pi(self, *args, **kw):
    ib = opi(self, *args, **kw)
    ROWS[:] = [self.req_states.index_to_req_id.get(int(i)).split('-')[0] for i in ib.idx_mapping_np]
    return ib
MR.GPUModelRunner.prepare_inputs = pi
ofq = vllm111.kv_fq
def kvw(impl, kv_cache, md, mode, nkv, D):
    ofq(impl, kv_cache, md, mode, nkv, D)
    if not ROWS or md is None: return
    l = vllm111._att_l(impl)
    sl = md.seq_lens[:len(ROWS)].tolist(); qs = md.query_start_loc[:len(ROWS) + 1].tolist()
    new = []
    for r, rid in enumerate(ROWS):
        if rid not in byid: continue
        e = sl[r]; ql = qs[r + 1] - qs[r]; s = e - ql
        if mode == 0 and ql == 1 and s % G == 0 and s >= 2 * G:
            assert s == P + len(LOG[rid]) - 1, (rid, s, len(LOG[rid]))
            new.append((r, rid, s // G - 2, s))
        elif mode == 1 and ql > 1:
            hi = (e - 1) // G - 1; lo = 0 if s == 0 else (s - 1) // G - 1
            new += [(r, rid, g, -1) for g in range(lo, hi)]
    if not new: return
    K, Vv = vllm111.kv_views(impl, kv_cache, nkv, D); BS = K.shape[1]
    for r, rid, g, cs in new:
        bt = md.block_table[r]; pos = torch.arange(g * G, (g + 1) * G, device=K.device); blk = bt[pos // BS].long(); off = (pos % BS).long()
        if a.mode == 'fix':
            src = FIXSRC[(rid, l, g)]; K[blk, off] = src[0].to(K.device); Vv[blk, off] = src[1].to(K.device); NOV['overwritten'] += 1
        kk = K[blk, off].cpu(); vv = Vv[blk, off].cpu(); NOV['coded'] += 1
        h = hashlib.md5(kk.view(torch.int16).numpy().tobytes() + vv.view(torch.int16).numpy().tobytes()).hexdigest()
        HASH[rid][f'{l},{g}'] = (h, cs)
        if a.mode == 'rec': PAYLOAD[rid][(rid, l, g)] = (kk.clone(), vv.clone())
vllm111.kv_fq = kvw
import vllm.v1.worker.gpu.sample.sampler as SM
oc = SM.Sampler.__call__
def call(self, logits, input_batch):
    rr = []
    for i, ri in enumerate(input_batch.idx_mapping_np):
        rid = self.req_states.index_to_req_id.get(int(ri))
        if rid is not None and rid.startswith('e147'): rr.append((i, rid.split('-')[0]))
    if rr:
        with torch.no_grad():
            ix = torch.tensor([i for i, _ in rr], device=logits.device)
            tv, ti = logits.index_select(0, ix).float().topk(20, dim=-1)
            pr = torch.softmax(tv, -1); cb = pr.cumsum(-1) - pr
            pr = torch.where(cb < 0.95, pr, torch.zeros_like(pr)); pr = pr / pr.sum(-1, keepdim=True)
            ti, pr = ti.int().cpu().numpy(), pr.cpu().numpy()
        for n, (_, b) in enumerate(rr): LOG[b].append((ti[n], pr[n]))
    return oc(self, logits, input_batch)
SM.Sampler.__call__ = call
MML = (16384 + 16 + 1023) // 1024 * 1024
llm = LLM(model=MODEL_DIR, dtype='bfloat16', max_model_len=MML, gpu_memory_utilization=a.util, max_num_seqs=a.max_seqs, max_num_batched_tokens=MML,
          enable_prefix_caching=False, enable_chunked_prefill=False, mamba_ssm_cache_dtype='float32', seed=0, enable_trace_replay=True,
          limit_mm_per_prompt={'image': 0, 'video': 0}, attention_backend='TRITON_ATTN', compilation_config={'cudagraph_mode': 'PIECEWISE'})
eng = llm.llm_engine
for rq, j in byid.items(): eng.add_request(rq, TokensPrompt(prompt_token_ids=j[1]), j[2])
os.makedirs(f'{X}/out/{a.tag}', exist_ok=True)
t0 = time.time(); done_n = 0; tlast = t0
while done_n < len(jobs):
    outs_ = eng.step()
    if not outs_ and not eng.has_unfinished_requests(): raise RuntimeError('engine idle')
    for o_ in outs_:
        if not o_.finished: continue
        b = o_.request_id.split('-')[0]; w, ids, sp = byid[b]; done_n += 1
        g = list(o_.outputs[0].token_ids); pre = sum(1 for r in vllm111.PREEMPTED if r.split('-')[0] == b)
        assert g == list(sp.trace_decode_token_ids), (b, len(g))
        L = LOG[b]; assert len(L) == len(g), (b, len(L), len(g))
        np.savez(f"{X}/out/{a.tag}/d{w:02d}.npz", ids=np.stack([u for u, _ in L]), probs=np.stack([v for _, v in L]).astype(np.float32), preempted=pre,
                 hashes=json.dumps(HASH[b]))
        LOG[b] = None
    if time.time() - tlast > 60:
        tlast = time.time(); print(f'[run147] {tlast - t0:.0f}s finished {done_n}/{len(jobs)} preempt {len(vllm111.PREEMPTED)} {NOV}', flush=True)
if a.mode == 'rec':
    torch.save({k: v for d in PAYLOAD.values() for k, v in d.items()}, f'{X}/pay/{a.tag}.pt')
print(f'[run147] done {a.tag}: {done_n}/{len(jobs)} {time.time() - t0:.0f}s preempt {len(vllm111.PREEMPTED)} {NOV}', flush=True)
