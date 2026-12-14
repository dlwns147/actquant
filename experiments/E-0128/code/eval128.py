"""E-0128 p1 eval128: MANY plans per loaded model (no reload per plan). Copy of E-0124 jsd124 / E-0125 jsd125 (trace replay, teacher top-128 + tail JSD) with
 (a) the KV width map swapped IN PLACE between plans (vllm121.MIX['W'], MIX['QM'].copy_),
 (b) the state plan swapped in place on the E-0125 fast path (fq125.S['plan'], S['lay'] cleared),
 (c) a worker loop: jobs = <inbox>/<id>.json {id, W [8][4][2], state_bits [24][32] (32 = fp32 head)}; result cells/<id>.{npz,json}; stops when <inbox>/STOP exists
     or after --idle-exit seconds without a job; claim = mkdir <inbox>/claims/<id> (several workers can share one inbox),
 (d) --sub: trace subset (cheap variant), --kv K3|PK|A0 modes for known-answer runs (one plan per launch, schedule T / LUT fixed at start).
KV schedule of a worker: static map, sched121 'static' at --mb (default 400 MB: B_b >= 16K, no compaction; the JSD is then the pure quantization effect of the plan,
caps and lengths are applied afterwards by lookup128). state fp32 plan (all heads 32) runs vLLM's own kernel (fq125 fused off) = E-0118 bit path.
usage: python eval128.py --traces p6/traces118p6.json --teacher-file p6/teacher_A0.pt --calib calib118.pt --inbox inbox --out cells [--mb 400] [--kv MIX] [--sub idx.json]"""
import argparse, json, os, sys, time
T_PROC = time.time()
os.environ.setdefault('VLLM_ENABLE_V1_MULTIPROCESSING', '0'); os.environ.setdefault('VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE', '0')
p = argparse.ArgumentParser()
p.add_argument('--kv', default='MIX', choices=['MIX', 'K3', 'PK', 'A0']); p.add_argument('--mb', type=float, default=400); p.add_argument('--sched-arm', default='PK')
p.add_argument('--traces', required=True); p.add_argument('--teacher-file', required=True); p.add_argument('--calib', default='calib118.pt')
p.add_argument('--inbox', required=True); p.add_argument('--out', required=True); p.add_argument('--sub', default='')
p.add_argument('--idle-exit', type=float, default=600); p.add_argument('--max-plans', type=int, default=0); p.add_argument('--keep64', action='store_true')
p.add_argument('--K', type=int, default=128); p.add_argument('--util', type=float, default=0.75); p.add_argument('--res', default='code/reservation.json')
p.add_argument('--model', default='/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16'); p.add_argument('--attn', default='TRITON_ATTN')
p.add_argument('--items', default='items/pilot118.json'); p.add_argument('--tag', default='w')
a = p.parse_args()
os.environ['E111_LSTAR'] = '0'
import sched121
MODEL_ = json.load(open(a.res))['model']
KV = a.kv; SCH = None
if KV != 'A0':
    SCH = sched121.Sched(MODEL_, 'PK' if KV == 'PK' else 'static', a.sched_arm, a.mb * 1e6, W=sched121.uniform(3) if KV == 'K3' else (sched121.uniform(4) if KV == 'MIX' else None))
    if KV == 'PK': os.environ['E111_PK'] = json.dumps(dict(bits=[8, 4, 2], T={str(l): SCH.T for l in range(8)}))
import vllm111
if KV == 'A0': vllm111.install('A0')
import torch
import numpy as np
if KV != 'A0':
    LUT = torch.tensor([SCH.Bb(P) if SCH.Bb(P) >= 128 else 128 for P in range(2048)], dtype=torch.int64, device='cuda')
    import vllm121; vllm121.install('PK' if KV == 'PK' else 'M', None, LUT, W=None if KV == 'PK' else SCH.W)
    import fq125
    CAL = torch.load(a.calib, map_location='cpu', weights_only=False); KEYS = sorted(CAL['w'])
    os.makedirs(a.out, exist_ok=True); p0 = f'{a.out}/_all32_{a.tag}.pt'
    torch.save({'class': 'GGA', 'bits': 4, 'group': 32, 'pivots': 0, 'candidates': [2, 4, 6, 8, 16, 32],
                'plan': {k: (torch.full((CAL['w'][k].shape[0],), 32, dtype=torch.int64), CAL['w'][k]) for k in KEYS}}, p0)
    fq125.install(p0); os.remove(p0)
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt
from transformers import AutoTokenizer
import vllm.v1.worker.gpu.sample.sampler as SM

TR = json.load(open(a.traces)); FULL_BASE = [0]
for t in TR: FULL_BASE.append(FULL_BASE[-1] + len(t['gen_ids']))
SUB = json.load(open(a.sub)) if a.sub else list(range(len(TR)))
TR = [TR[i] for i in SUB]
items = {x['id']: x for x in json.load(open(a.items))}
tok = AutoTokenizer.from_pretrained(a.model)
lens = [len(t['gen_ids']) for t in TR]; base = [0]
for n_ in lens: base.append(base[-1] + n_)
N = base[-1]; dev = torch.device('cuda'); K = a.K
TTOK = torch.tensor([g for t in TR for g in t['gen_ids']] + [0], dtype=torch.int64, device=dev)
H = dict(live=False, base_np=None, base=None, len=None, dirty=False, calls=0)
CNT = torch.zeros(N + 1, dtype=torch.int32, device=dev)
tf = torch.load(a.teacher_file, map_location='cpu', weights_only=False)
assert tf['ids'] == [x['id'] for x in json.load(open(a.traces))], 'teacher file does not match these traces'
rows = torch.cat([torch.arange(FULL_BASE[i], FULL_BASE[i + 1]) for i in SUB])
T_IDS = torch.cat([tf['top_ids'][rows].to(torch.int64), torch.zeros(1, K, dtype=torch.int64)]).to(dev)
T_LP = torch.cat([tf['top_lp'][rows].double(), torch.full((1, K), -50.0, dtype=torch.float64)]).to(dev); del tf
O_JSD = torch.zeros(N + 1, dtype=torch.float64, device=dev); O_NLL = torch.zeros(N + 1, dtype=torch.float32, device=dev); O_TOP1 = torch.zeros(N + 1, dtype=torch.bool, device=dev)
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
        idx = idx0.clamp_min(0); rs = self.req_states
        st = (rs.total_len.gpu[idx].long() - rs.prompt_len.gpu[idx].long())
        b = H['base'][idx]; L = H['len'][idx]
        ok = (idx0 >= 0) & (b >= 0) & (st >= 0) & (st < L)
        flat = torch.where(ok, b + st, torch.full_like(st, N))
        lp = torch.log_softmax(logits.float(), dim=-1)
        tk = TTOK[flat]
        tlp = lp.gather(1, tk[:, None])[:, 0]
        ids = T_IDS[flat]; P = T_LP[flat].exp(); Q = lp.gather(1, ids).double().exp()
        P = torch.cat([P, (1 - P.sum(1, keepdim=True)).clamp_min(0)], 1); Q = torch.cat([Q, (1 - Q.sum(1, keepdim=True)).clamp_min(0)], 1)
        M = 0.5 * (P + Q)
        j = 0.5 * (torch.special.xlogy(P, P) - torch.special.xlogy(P, M)).sum(1) + 0.5 * (torch.special.xlogy(Q, Q) - torch.special.xlogy(Q, M)).sum(1)
        O_JSD[flat] = j; O_NLL[flat] = -tlp; O_TOP1[flat] = lp.argmax(-1) == ids[:, 0]
        CNT.index_add_(0, flat, torch.ones_like(flat, dtype=torch.int32))
        H['calls'] += 1
    return _call(self, logits, input_batch)


SM.Sampler.add_request = add_request; SM.Sampler.__call__ = call
prompts = []
for j, t in enumerate(TR):
    x = items[t['id']]
    ids = tok(tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids
    assert len(ids) == t['n_in'], (t['id'], len(ids), t['n_in']); prompts.append(ids)
MML = (max(len(ids) + lens[j] for j, ids in enumerate(prompts)) + 16 + 1023) // 1024 * 1024
print(f'[eval128] kv {KV} mb {a.mb} sched {SCH.info() if SCH else None} traces {len(TR)} N {N} MML {MML}', flush=True)
llm = LLM(model=a.model, dtype='bfloat16', max_model_len=MML, gpu_memory_utilization=a.util, max_num_seqs=max(len(TR), 8), max_num_batched_tokens=MML,
          enable_prefix_caching=False, enable_chunked_prefill=False, mamba_ssm_cache_dtype='float32', seed=0, enable_trace_replay=True,
          limit_mm_per_prompt={'image': 0, 'video': 0}, attention_backend=a.attn, compilation_config={'cudagraph_mode': 'PIECEWISE'})
H['live'] = True
eng = llm.llm_engine
print(f'[eval128] model loaded {time.time() - T_PROC:.0f}s', flush=True)


def set_plan(W, bits):
    """swap the KV map and the state plan in place (no reload)."""
    if KV != 'A0' and KV != 'PK':
        vllm121.MIX['W'] = W
        vllm121.MIX['QM'].copy_((2.0 ** torch.tensor(W, dtype=torch.float32) - 1.0).cuda().contiguous())
    if KV != 'A0':
        bits = torch.as_tensor(bits, dtype=torch.int64); allfp = bool((bits == 32).all())
        fq125.S['plan'] = {j: (bits[j].clone(), CAL['w'][k].clone()) for j, k in enumerate(KEYS)}; fq125.S['lay'].clear()
        fq125.S['fused'] = not allfp                  # all-fp32 state = vLLM's own kernel (bit path of E-0118 PK)


def run_plan(pid, W, bits):
    CNT.zero_(); O_JSD.zero_(); O_NLL.zero_(); O_TOP1.zero_(); H['calls'] = 0; H['dirty'] = True
    pre0 = len(vllm111.PREEMPTED); ov0 = vllm121.STATS.get('over_rows', 0) if SCH else 0
    set_plan(W, bits)
    byid = {}
    for j, ids in enumerate(prompts):
        sp = SamplingParams(temperature=0.0, max_tokens=lens[j], ignore_eos=True, stop_token_ids=[], seed=j, skip_special_tokens=False, detokenize=False,
                            trace_decode_token_ids=[int(g) for g in TR[j]['gen_ids']], extra_args=dict(p6_base=base[j], p6_len=lens[j]))
        eng.add_request(f'{pid}r{j}', TokensPrompt(prompt_token_ids=ids), sp); byid[f'{pid}r{j}'] = j
    def key(rid):
        if rid in byid: return rid
        return next(k for k in byid if rid.startswith(k + '-') or k.startswith(rid + '-'))
    t0 = time.time(); done_n = 0; mism = []
    while done_n < len(prompts):
        outs_ = eng.step()
        if not outs_ and not eng.has_unfinished_requests(): raise RuntimeError('engine idle')
        for o in outs_:
            if not o.finished: continue
            j = byid[key(o.request_id)]; done_n += 1; g = list(o.outputs[0].token_ids)
            if g != TR[j]['gen_ids']: mism.append((TR[j]['id'], len(g)))
    torch.cuda.synchronize(); sec = time.time() - t0
    c = CNT[:N].cpu(); bad = int((c != 1).sum()); pre = len(vllm111.PREEMPTED) - pre0
    jsd = O_JSD[:N].cpu().numpy(); nll = O_NLL[:N].cpu().numpy(); t1 = O_TOP1[:N].cpu().numpy()
    R = dict(last512=[], whole=[], pre512=[], pos8_16K=[])
    for n in range(len(TR)):
        x = jsd[base[n]:base[n] + lens[n]]; R['last512'].append(float(x[-512:].mean())); R['whole'].append(float(x.mean())); R['pre512'].append(float(x[:512].mean()))
        R['pos8_16K'].append(float(x[8192:16384].mean()) if lens[n] > 8192 else None)
    v8 = [v for v in R['pos8_16K'] if v is not None]
    info = dict(id=pid, sec=sec, N=N, n=len(TR), sub=SUB if a.sub else None, last512=float(np.mean(R['last512'])), whole=float(np.mean(R['whole'])), pos8_16K=float(np.mean(v8)),
                top1_mean=float(t1.mean()), nll_mean=float(nll.astype(np.float64).mean()), jsd_tok_mean=float(jsd.mean()), per_item=R, count_not_one=bad, token_mismatch=len(mism),
                preempted=pre, over_rows=(vllm121.STATS.get('over_rows', 0) - ov0) if SCH else 0, calls=H['calls'], gpu=torch.cuda.get_device_name(), proc_sec=time.time() - T_PROC)
    with open(f'{a.out}/{pid}.npz.tmp', 'wb') as fh: np.savez(fh, jsd=jsd if a.keep64 else jsd.astype(np.float32), nll=nll, top1=t1)
    os.replace(f'{a.out}/{pid}.npz.tmp', f'{a.out}/{pid}.npz')
    json.dump(info, open(f'{a.out}/{pid}.json.tmp', 'w')); os.replace(f'{a.out}/{pid}.json.tmp', f'{a.out}/{pid}.json')
    print(f'[eval128] {pid} last512 {info["last512"]:.6e} whole {info["whole"]:.6e} sec {sec:.0f} bad {bad} mism {len(mism)} pre {pre} over {info["over_rows"]}', flush=True)
    return info


os.makedirs(f'{a.inbox}/claims', exist_ok=True); os.makedirs(a.out, exist_ok=True)
done = 0; last = time.time()
while True:
    if os.path.exists(f'{a.inbox}/STOP') or (a.max_plans and done >= a.max_plans): break
    job = None
    for f in sorted(os.listdir(a.inbox)):
        if not f.endswith('.json'): continue
        pid = f[:-5]
        if os.path.exists(f'{a.out}/{pid}.json'): continue
        try: os.mkdir(f'{a.inbox}/claims/{pid}')
        except FileExistsError: continue
        job = (pid, json.load(open(f'{a.inbox}/{f}'))); break
    if job is None:
        if time.time() - last > a.idle_exit: print('[eval128] idle exit', flush=True); break
        time.sleep(5); continue
    pid, d = job
    try: run_plan(pid, d['W'], d['state_bits'])
    except Exception as e:
        import traceback; traceback.print_exc(); json.dump(dict(id=pid, error=repr(e)), open(f'{a.out}/{pid}.err', 'w')); sys.exit(4)
    done += 1; last = time.time()
print('[eval128] done', done, flush=True)
