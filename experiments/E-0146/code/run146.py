"""E-0146 p1: teacher-force A0 traces (original P52DB7 gen_ids, K3 KV, W4, DB7-style fq125 state with plan --plan) through vLLM trace replay; log the post-sampler
distribution (temperature 1, top_k 20, top_p 0.95 = deployed) at every step: top-20 ids + renormalised probs. Output npz per request. Copy of run142.py skeleton."""
import argparse, json, os, sys, time, random
os.environ.setdefault('VLLM_ENABLE_V1_MULTIPROCESSING', '0'); os.environ.setdefault('VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE', '0')
p = argparse.ArgumentParser()
p.add_argument('--plan', required=True); p.add_argument('--tag', required=True); p.add_argument('--out', required=True)
p.add_argument('--n', type=int, default=32); p.add_argument('--only', type=int, default=-1)   # --only i: just the i-th selected trace (solo setup check)
p.add_argument('--max-seqs', type=int, default=32); p.add_argument('--util', type=float, default=0.85)
a = p.parse_args()
os.environ['E111_LSTAR'] = '0'
RT = '/SSD/actquant_rloop/E-0128'
MODEL_DIR = '/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16'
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
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(MODEL_DIR)
items = {x['id']: x for x in json.load(open('/SSD/actquant_rloop/E-0132/items/fresh120_p12.json'))}
rows = [json.loads(l) for l in open('/SSD/actquant_rloop/E-0132/acc52/P52DB7_pm.jsonl')]
el = {}
for r in sorted(rows, key=lambda r: (r['id'], r['k'])):
    if r['n_gen'] >= 4096 and r['id'] in items and r['id'] not in el: el[r['id']] = r      # one trace per item (lowest k)
ids_sel = sorted(random.Random(146).sample(sorted(el), 32))
sel = [el[i] for i in ids_sel]
if a.only >= 0: sel = [sel[a.only]]
os.makedirs(a.out, exist_ok=True)
jobs = []
for o in sel:
    x = items[o['id']]
    ids = tok(tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids
    assert len(ids) == o['n_in']
    sp = SamplingParams(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, max_tokens=o['n_gen'], seed=o['seed'], skip_special_tokens=False, detokenize=False,
                        trace_decode_token_ids=[int(t) for t in o['gen_ids']])
    jobs.append((x, ids, sp, o))
jobs.sort(key=lambda j: -len(j[1]))
byid = {f'e146r{n:04d}': j for n, j in enumerate(jobs)}
LOG = {b: [] for b in byid}
import vllm.v1.worker.gpu.sample.sampler as SM
oc = SM.Sampler.__call__
def call(self, logits, input_batch):
    rr = []
    for i, ri in enumerate(input_batch.idx_mapping_np):
        rid = self.req_states.index_to_req_id.get(int(ri))
        if rid is not None and rid.startswith('e146'): rr.append((i, rid.split('-')[0]))
    if rr:
        with torch.no_grad():
            ix = torch.tensor([i for i, _ in rr], device=logits.device)
            tv, ti = logits.index_select(0, ix).float().topk(20, dim=-1)            # temperature 1; top_k 20
            pr = torch.softmax(tv, -1); cb = pr.cumsum(-1) - pr                      # top_p 0.95: keep token iff cumulative mass before it < p
            pr = torch.where(cb < 0.95, pr, torch.zeros_like(pr)); pr = pr / pr.sum(-1, keepdim=True)
            ti, pr = ti.int().cpu().numpy(), pr.cpu().numpy()
        for n, (_, b) in enumerate(rr): LOG[b].append((ti[n], pr[n]))
    return oc(self, logits, input_batch)
SM.Sampler.__call__ = call
MML = (max(len(j[1]) + j[3]['n_gen'] for j in jobs) + 16 + 1023) // 1024 * 1024
llm = LLM(model=MODEL_DIR, dtype='bfloat16', max_model_len=MML, gpu_memory_utilization=a.util, max_num_seqs=a.max_seqs, max_num_batched_tokens=MML,
          enable_prefix_caching=False, enable_chunked_prefill=False, mamba_ssm_cache_dtype='float32', seed=0, enable_trace_replay=True,
          limit_mm_per_prompt={'image': 0, 'video': 0}, attention_backend='TRITON_ATTN', compilation_config={'cudagraph_mode': 'PIECEWISE'})
eng = llm.llm_engine
for rq, j in byid.items(): eng.add_request(rq, TokensPrompt(prompt_token_ids=j[1]), j[2])
t0 = time.time(); done_n = 0; tlast = t0
while done_n < len(jobs):
    outs_ = eng.step()
    if not outs_ and not eng.has_unfinished_requests(): raise RuntimeError('engine idle')
    for o_ in outs_:
        if not o_.finished: continue
        b = o_.request_id.split('-')[0]; x, ids, sp, o = byid[b]; done_n += 1
        g = list(o_.outputs[0].token_ids); pre = sum(1 for r in vllm111.PREEMPTED if r.split('-')[0] == b)
        assert g == o['gen_ids'], (b, len(g), len(o['gen_ids']))
        L = LOG[b]; assert len(L) == len(g), (b, len(L), len(g))
        import numpy as np
        np.savez(f"{a.out}/{a.tag}_{x['id'].replace('|', '_')}_{o['k']}.npz", ids=np.stack([u for u, _ in L]), probs=np.stack([v for _, v in L]).astype(np.float32),
                 gen=np.array(g), preempted=pre, n_in=len(ids))
        LOG[b] = None
    if time.time() - tlast > 60:
        tlast = time.time(); print(f'[run146] {tlast - t0:.0f}s finished {done_n}/{len(jobs)} preempt {len(vllm111.PREEMPTED)}', flush=True)
print(f'[run146] done {a.tag}: {done_n}/{len(jobs)} {time.time() - t0:.0f}s preempt {len(vllm111.PREEMPTED)}', flush=True)
