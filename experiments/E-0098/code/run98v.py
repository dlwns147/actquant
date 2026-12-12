"""E-0098 exec_17 (D-088): MATH generation on stock vLLM with vllm98 fake KV / state codecs. One process = one arm x item sets.
usage: python run98v.py --arm R|K|K2|S5|K3S5|K2S5|A0|S|Sb --sets short200,e90 --out <dir> [--cap 16384] [--n 0] [--name <arm>] [--util 0.88]
Rows: <out>/<name>_<set>.jsonl (fields as packed98.main rows; engine 'v98-fake-<arm>'), timing <out>/timing_<name>.jsonl.
Sampler: vLLM's own seeded sampling, temperature 1.0 / top-k 20 / top-p 0.95 / min-p 0 (= E-0064 sampler.py's distribution) with
seed 64000 + idx per request; the E-0064 inverse-CDF stream is NOT reproduced (other random numbers), so tokens differ from the packed
engine even at equal logits. Stops on <|im_end|> (and vLLM's eos)."""
import argparse, json, os, sys, time
os.environ.setdefault('VLLM_ENABLE_V1_MULTIPROCESSING', '0')
os.environ.setdefault('VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE', '0')
p = argparse.ArgumentParser()
p.add_argument('--arm', required=True); p.add_argument('--sets', default='short200,e90'); p.add_argument('--out', required=True)
p.add_argument('--cap', type=int, default=16384); p.add_argument('--n', type=int, default=0); p.add_argument('--name', default='')
p.add_argument('--util', type=float, default=0.88); p.add_argument('--max-seqs', type=int, default=512); p.add_argument('--batched', type=int, default=16384)
p.add_argument('--model', default='/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16'); p.add_argument('--eager', action='store_true'); p.add_argument('--attn', default='TRITON_ATTN'); p.add_argument('--cg', default='PIECEWISE'); p.add_argument('--max-sec', type=float, default=0)
a = p.parse_args()
import vllm98
vllm98.install(a.arm)
import torch
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt
SETS = {'short200': '/SSD/actquant_rloop/E-0100/short200.json', 'e90': '/SSD/actquant_rloop/work/rloop/experiments/E-0090/results/items/items.json'}
SEED_BASE = 64000
name = a.name or a.arm
os.makedirs(a.out, exist_ok=True)
LOCK = f'{a.out}/{name}.running'                         # another process (other GPU) runs this arm: skip (no duplicate rows)
if os.path.exists(LOCK):
    try: pid = int(open(LOCK).read().split()[0]); os.kill(pid, 0); print(f'[run98v] {name} running in pid {pid} ({open(LOCK).read().strip()}); skip', flush=True); sys.exit(0)
    except (ProcessLookupError, ValueError): pass
open(LOCK, 'w').write(f'{os.getpid()} {os.uname().nodename} {os.environ.get("CUDA_VISIBLE_DEVICES")}')
import atexit; atexit.register(lambda: os.path.exists(LOCK) and open(LOCK).read().split()[0] == str(os.getpid()) and os.remove(LOCK))
llm = LLM(model=a.model, dtype='bfloat16', max_model_len=a.cap + 2048, gpu_memory_utilization=a.util, max_num_seqs=a.max_seqs,
          max_num_batched_tokens=a.batched if vllm98.CFG['state'] is None else max(a.batched, a.cap + 2048), enable_prefix_caching=False, enable_chunked_prefill=vllm98.CFG['state'] is None, mamba_ssm_cache_dtype='float32', seed=0,
          limit_mm_per_prompt={'image': 0, 'video': 0}, enforce_eager=a.eager, attention_backend=a.attn,
          compilation_config=None if a.eager else {'cudagraph_mode': a.cg})
tok = llm.get_tokenizer(); IM_END = tok.convert_tokens_to_ids('<|im_end|>')
jobs = []
for s in a.sets.split(','):
    its = json.load(open(SETS[s]))
    if a.n: its = its[:a.n]
    fn = f'{a.out}/{name}_{s}.jsonl'
    done = {json.loads(l)['id'] for l in open(fn)} if os.path.exists(fn) else set()
    for x in its:
        if x['id'] in done: continue
        ids = tok(tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids
        assert len(ids) + 16 < 2048, len(ids)
        jobs.append((s, fn, x, ids))
print(f'[run98v] arm {a.arm} kv_bits {vllm98.CFG["kv_bits"]} state {vllm98.CFG["state"]} items {len(jobs)} cap {a.cap}', flush=True)
if not jobs: sys.exit(0)
sps = [SamplingParams(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, max_tokens=a.cap, seed=SEED_BASE + int(x['idx']), stop_token_ids=[IM_END],
                      skip_special_tokens=False, detokenize=False) for _, _, x, _ in jobs]
t0 = time.time()
eng = llm.llm_engine; byid = {}
try:
    for n, ((s_, fn, x, ids), sp) in enumerate(zip(jobs, sps)):
        eng.add_request(f'e98r{n}', TokensPrompt(prompt_token_ids=ids), sp); byid[f'e98r{n}'] = (s_, fn, x, ids)
    STEP = eng.step
except Exception as e:                                   # fallback: one generate call (rows written at its end)
    print(f'[run98v] add_request failed ({type(e).__name__}: {e}); using llm.generate', flush=True)
    assert not byid, 'partial add_request'
    _outs = llm.generate([TokensPrompt(prompt_token_ids=ids) for *_, ids in jobs], sps, use_tqdm=False)
    for n, (j_, o) in enumerate(zip(jobs, _outs)): byid[o.request_id] = j_
    _q = [list(_outs)]
    STEP = lambda: _q.pop() if _q else []
def key(rid):
    if rid in byid: return rid
    return next(k for k in byid if rid.startswith(k + '-') or k.startswith(rid + '-'))
ntok = 0; cur = {}; done_n = 0; tlast = t0; trace = []
while done_n < len(jobs):
    outs_ = STEP()
    if not outs_ and not eng.has_unfinished_requests() and done_n < len(jobs): raise RuntimeError(f'engine idle with {len(jobs) - done_n} rows missing')
    for o in outs_:
        cur[o.request_id] = len(o.outputs[0].token_ids)
        if not o.finished: continue
        rk = key(o.request_id); s_, fn, x, ids = byid[rk]; done_n += 1
        g = list(o.outputs[0].token_ids); ntok += len(g); stop = bool(g) and g[-1] == IM_END; pre = sum(1 for r in vllm98.PREEMPTED if r == o.request_id or r.startswith(rk + '-'))
        with open(fn, 'a') as f:
            f.write(json.dumps(dict(model='hybrid', engine='v98-fake-' + a.arm, arm=name, path='vllm-fake', bench='math', id=x['id'], idx=x['idx'], gold=x['gold'], level=x['level'],
                                    subject=x['subject'], cap=a.cap, n_tokens=len(g), gen_ids=g, hit_cap=not stop, finish=o.outputs[0].finish_reason, preempted=pre, prompt_len=len(ids),
                                    t_done=round(time.time() - t0, 1), text=tok.decode(g, skip_special_tokens=False))) + '\n')
    if a.max_sec and time.time() - t0 > a.max_sec:      # fixed-window bench: stop, rows of unfinished requests are not written
        print(f'[run98v] window {a.max_sec:.0f}s reached: {sum(cur.values())} tokens generated, {done_n} finished', flush=True); break
    if time.time() - tlast > 60:
        tlast = time.time(); gen = sum(cur.values()); trace.append((round(tlast - t0, 1), gen, done_n))
        print(f'[run98v] {tlast - t0:.0f}s generated {gen} tokens ({gen / (tlast - t0):.0f} tok/s), finished {done_n}/{len(jobs)}, preempt {vllm98.STATS.get("preempt", 0)}', flush=True)
sec = time.time() - t0
if a.max_sec: ntok = sum(cur.values())
rec = dict(arm=a.arm, name=name, cg=a.cg, attn=a.attn, max_sec=a.max_sec, finished=done_n, sets=a.sets, n=len(jobs), cap=a.cap, sec=sec, gen_tokens=ntok, tok_per_s=ntok / sec, util=a.util, max_seqs=a.max_seqs,
           peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30, gpu=torch.cuda.get_device_name(), stats=dict(vllm98.STATS), host=os.uname().nodename,
           t_start=t0, trace=trace)
open(f'{a.out}/timing_{name}.jsonl', 'a').write(json.dumps(rec) + '\n')
print(f'[run98v] done {a.arm}: {len(jobs)} items {ntok} tokens {sec:.0f}s {ntok / sec:.0f} tok/s; stats {vllm98.STATS}', flush=True)
