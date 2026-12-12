"""E-0110 exec_1: arm LS (late fp32 -> GGA+PW switch) / K3S5 / K / LS-test on the vLLM fake-quant runner (vllm110 = vllm98 + arm LS).
  python run110.py --arm LS --budget-mb 100 --out <dir> [--sets math,zebra] [--max-sec S] [--cap 16384] [--n N] [--ids a,b]
Items: MATH e90 (exec_17 item set) + ZebraLogic (E-0106 zebra.json) whose A0 output (E-0098 exec_17 / E-0108 zebra_prod A0 rows) is >= 4096 tokens;
sampler / seeds as exec_17 / run108z (T 1, top-p .95, top-k 20, seed 64000 + idx), cap 16,384; whole prompt prefilled in one step (as run108z).
L* (total sequence length at which the live fp32 state is encoded) = smallest L with KV3 bytes(L) [prereg formula, E-0108 joint108.kv_bytes] + 50,331,648 B >= M.
--lstar overrides (0 = K3S5, 99999999 = K). Rows: <out>/<arm>_<tag>_<set>.jsonl."""
import argparse, json, os, sys, time
os.environ.setdefault('VLLM_ENABLE_V1_MULTIPROCESSING', '0'); os.environ.setdefault('VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE', '0')
p = argparse.ArgumentParser()
p.add_argument('--arm', required=True); p.add_argument('--out', required=True); p.add_argument('--tag', default='')
p.add_argument('--budget-mb', type=float, default=0); p.add_argument('--lstar', type=int, default=-1)
p.add_argument('--sets', default='math,zebra'); p.add_argument('--cap', type=int, default=16384); p.add_argument('--n', type=int, default=0); p.add_argument('--ids', default='')
p.add_argument('--max-sec', type=float, default=0); p.add_argument('--util', type=float, default=0.85); p.add_argument('--max-seqs', type=int, default=96)
p.add_argument('--model', default='/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16'); p.add_argument('--attn', default='TRITON_ATTN')
a = p.parse_args()
NL, NKV, D, G = 8, 4, 256, 128; FP32_STATE = 50_331_648
def kv_bytes(b, L):
    t = (L // G) * G
    return NL * NKV * 2 * (D * t * b // 8 + 8 * t + D * (L - t) * 2)
if a.lstar >= 0: LSTAR = a.lstar
elif a.budget_mb > 0:
    LSTAR = next(L for L in range(1, 40000) if kv_bytes(3, L) + FP32_STATE >= a.budget_mb * 1e6)
else: LSTAR = 0
os.environ['E110_LSTAR'] = str(LSTAR)
import vllm110
vllm110.install(a.arm)
import torch
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt
from transformers import AutoTokenizer
from tasks_tmpl import template
X = '/SSD/actquant_rloop'
tok = AutoTokenizer.from_pretrained(a.model)
jobs = []
os.makedirs(a.out, exist_ok=True)
tagn = f'_{a.tag}' if a.tag else ''
if 'math' in a.sets.split(','):
    a0 = {json.loads(l)['id']: json.loads(l)['n_tokens'] for l in open(f'{X}/E-0098/x17/prod/A0_e90.jsonl')}
    for x in json.load(open(f'{X}/work/rloop/experiments/E-0090/results/items/items.json')):
        if a0.get(x['id'], 0) < 4096: continue
        ids = tok(tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids
        jobs.append(('math', f'{a.out}/{a.arm}{tagn}_math.jsonl', x, ids, a0[x['id']]))
if 'zebra' in a.sets.split(','):
    a0 = {json.loads(l)['id']: json.loads(l)['n_gen'] for l in open(f'{X}/E-0108/zebra_prod/zebra/A0.jsonl')}
    for x in json.load(open(f'{X}/work/rloop/experiments/E-0106/results/raw/items/zebra.json')):
        if a0.get(x['id'], 0) < 4096: continue
        jobs.append(('zebra', f'{a.out}/{a.arm}{tagn}_zebra.jsonl', x, tok(template(tok, x), add_special_tokens=False).input_ids, a0[x['id']]))
if a.ids: keep = set(a.ids.split(',')); jobs = [j for j in jobs if j[2]['id'] in keep]
jobs.sort(key=lambda j: -j[4])                       # longest A0 output first: they cannot finish late
if a.n: jobs = jobs[:a.n]
done = {}
for fn in {j[1] for j in jobs}:
    if os.path.exists(fn): done[fn] = {json.loads(l)['id'] for l in open(fn)}
jobs = [j for j in jobs if j[2]['id'] not in done.get(j[1], set())]
MML = (max(len(j[3]) for j in jobs) + a.cap + 16 + 1023) // 1024 * 1024
print(f'[run110] arm {a.arm} LSTAR {LSTAR} (budget {a.budget_mb} MB) items {len(jobs)} cap {a.cap} max_model_len {MML} max_seqs {a.max_seqs}', flush=True)
llm = LLM(model=a.model, dtype='bfloat16', max_model_len=MML, gpu_memory_utilization=a.util, max_num_seqs=a.max_seqs, max_num_batched_tokens=MML,
          enable_prefix_caching=False, enable_chunked_prefill=False, mamba_ssm_cache_dtype='float32', seed=0,
          limit_mm_per_prompt={'image': 0, 'video': 0}, attention_backend=a.attn, compilation_config={'cudagraph_mode': 'PIECEWISE'})
IM_END = tok.convert_tokens_to_ids('<|im_end|>')
eng = llm.llm_engine; byid = {}
for n, (s_, fn, x, ids, _) in enumerate(jobs):
    sp = SamplingParams(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, max_tokens=a.cap, seed=64000 + int(x['idx']), stop_token_ids=[IM_END], skip_special_tokens=False, detokenize=False)
    eng.add_request(f'e110r{n}', TokensPrompt(prompt_token_ids=ids), sp); byid[f'e110r{n}'] = jobs[n]
def key(rid):
    if rid in byid: return rid
    return next(k for k in byid if rid.startswith(k + '-') or k.startswith(rid + '-'))
t0 = time.time(); done_n = 0; cur = {}; tlast = t0; ntok = 0; sw = None
while done_n < len(jobs):
    outs_ = eng.step()
    if not outs_ and not eng.has_unfinished_requests(): raise RuntimeError('engine idle')
    for o in outs_:
        cur[o.request_id] = len(o.outputs[0].token_ids)
        if not o.finished: continue
        rk = key(o.request_id); s_, fn, x, ids, a0n = byid[rk]; done_n += 1
        g = list(o.outputs[0].token_ids); ntok += len(g); stop = bool(g) and g[-1] == IM_END
        pre = sum(1 for r in vllm110.PREEMPTED if r == o.request_id or r.startswith(rk + '-'))
        row = dict(exp='E-0110', engine='v110-fake-' + a.arm, arm=a.arm + tagn, set=s_, id=x['id'], idx=x['idx'], lstar=LSTAR, budget_mb=a.budget_mb, n_in=len(ids), n_tokens=len(g),
                   n_gen=len(g), cap=a.cap, hit_cap=not stop, finish=o.outputs[0].finish_reason, preempted=pre, a0_n=a0n, t_done=round(time.time() - t0, 1), gen_ids=g,
                   text=tok.decode(g[:-1] if stop else g, skip_special_tokens=False))
        if s_ == 'math': row.update(gold=x['gold'], level=x['level'], subject=x['subject'], prompt_len=len(ids))
        else: row.update(size=x['meta']['size'], doc=x['doc'])
        with open(fn, 'a') as f: f.write(json.dumps(row) + '\n')
    if a.max_sec and time.time() - t0 > a.max_sec:
        print(f'[run110] window {a.max_sec:.0f}s reached: finished {done_n}/{len(jobs)}', flush=True); break
    if time.time() - tlast > 60:
        tlast = time.time(); gen = sum(cur.values()); print(f'[run110] {tlast - t0:.0f}s gen {gen} ({gen / (tlast - t0):.0f} tok/s) finished {done_n}/{len(jobs)} preempt {vllm110.STATS.get("preempt", 0)} stats {dict(vllm110.STATS)}', flush=True)
sec = time.time() - t0
rec = dict(arm=a.arm, lstar=LSTAR, budget_mb=a.budget_mb, finished=done_n, n=len(jobs), sec=sec, gen_tokens=sum(cur.values()), stats=dict(vllm110.STATS), gpu=torch.cuda.get_device_name(), host=os.uname().nodename,
           unfinished=[byid[k][2]['id'] for k in byid if k not in {key(r) for r in cur if False}][:0])
open(f'{a.out}/timing_{a.arm}{tagn}.jsonl', 'a').write(json.dumps(rec) + '\n')
print(f'[run110] done {a.arm}{tagn}: {done_n}/{len(jobs)} items {sec:.0f}s stats {dict(vllm110.STATS)}', flush=True)
