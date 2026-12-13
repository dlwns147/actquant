"""E-0113 exec_1 runner: one process = one eviction arm on a MATH item file (vLLM 0.35 fake quant, TRITON_ATTN, fp32 state; settings as run111).
  python run113.py --b 2|3|4|8|16 --scorer snap|rkv --Bb inf|audit|<int> --items <json> --out <dir> [--ids a,b] [--n N] [--k 0] [--cap 16384]
Sampler as run111 MATH (T 1, top-p .95, top-k 20, seed 64000 + idx + k), whole prompt prefilled in one step, prefix caching off.
--Bb audit: B_b(b, P) per sequence = bytes113.solve (peak <= PK's R); inf: evict nothing (reproduction arm).
Rows <out>/<arm>.jsonl; timing <out>/timing_<arm>.jsonl (gen tok/s)."""
import argparse, json, os, sys, time
os.environ.setdefault('VLLM_ENABLE_V1_MULTIPROCESSING', '0'); os.environ.setdefault('VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE', '0')
p = argparse.ArgumentParser()
p.add_argument('--b', type=int, required=True, choices=[2, 3, 4, 8, 16]); p.add_argument('--scorer', default='snap', choices=['snap', 'rkv'])
p.add_argument('--Bb', default='audit'); p.add_argument('--items', required=True); p.add_argument('--out', required=True); p.add_argument('--tag', default='')
p.add_argument('--ids', default=''); p.add_argument('--n', type=int, default=0); p.add_argument('--k', default='0'); p.add_argument('--cap', type=int, default=16384)
p.add_argument('--max-seqs', type=int, default=128); p.add_argument('--util', type=float, default=0.85); p.add_argument('--max-sec', type=float, default=0)
p.add_argument('--mml', type=int, default=0); p.add_argument('--plain', action='store_true')   # plain = vllm111 arm K (KV3 + fp32), throughput reference
p.add_argument('--res', default='/SSD/actquant_rloop/E-0111/code/reservation_pm.json'); p.add_argument('--mem', default='/SSD/actquant_rloop/E-0111/mem111.json')
p.add_argument('--model', default='/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16')
a = p.parse_args()
import torch, bytes113
arm = ('PLAINK' if a.plain else f'EV{a.b}{a.scorer}_{a.Bb}') + (f'_{a.tag}' if a.tag else '')
PMAX = 4096
if a.Bb == 'inf' or a.plain: lut = None
else:
    if a.Bb == 'audit':
        R = json.load(open(a.res))['math']['R']; M = json.load(open(a.mem)); fixed = M['fp32_state']['bytes'] + M['conv_state_bf16']
        lut = [bytes113.solve(a.b, P, a.scorer, R, fixed) for P in range(PMAX)]
    else: lut = [int(a.Bb)] * PMAX
    assert min(lut[:2048]) >= 256, lut[2047]
    lut = torch.tensor(lut, dtype=torch.int64, device='cuda')
import vllm113
if a.plain: vllm113.V.install('K')
else: vllm113.install(a.b, a.scorer, lut)
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(a.model)
IM_END = tok.convert_tokens_to_ids('<|im_end|>')
KS = [int(k) for k in a.k.split(',')]
items = json.load(open(a.items))
if a.ids: keep = a.ids.split(','); items = sorted([x for x in items if x['id'] in keep], key=lambda x: keep.index(x['id']))
if a.n: items = items[:a.n]
os.makedirs(a.out, exist_ok=True); fn = f'{a.out}/{arm}.jsonl'
jobs = []
for x in items:
    ids = tok(tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids
    assert len(ids) < 2048
    for k in KS:
        jobs.append((x, ids, k, SamplingParams(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, max_tokens=a.cap, seed=64000 + int(x['idx']) + k,
                                               stop_token_ids=[IM_END], skip_special_tokens=False, detokenize=False)))
MML = a.mml or (max(len(j[1]) + j[3].max_tokens for j in jobs) + 16 + 1023) // 1024 * 1024
print(f'[run113] arm {arm} jobs {len(jobs)} max_model_len {MML} max_seqs {a.max_seqs}', flush=True)
llm = LLM(model=a.model, dtype='bfloat16', max_model_len=MML, gpu_memory_utilization=a.util, max_num_seqs=a.max_seqs, max_num_batched_tokens=MML,
          enable_prefix_caching=False, enable_chunked_prefill=False, mamba_ssm_cache_dtype='float32', seed=0,
          limit_mm_per_prompt={'image': 0, 'video': 0}, attention_backend='TRITON_ATTN', compilation_config={'cudagraph_mode': 'PIECEWISE'})
eng = llm.llm_engine; byid = {}
for n, j in enumerate(jobs):
    eng.add_request(f'e113r{n}', TokensPrompt(prompt_token_ids=j[1]), j[3]); byid[f'e113r{n}'] = j
def key(rid):
    if rid in byid: return rid
    return next(k for k in byid if rid.startswith(k + '-') or k.startswith(rid + '-'))
t0 = time.time(); done_n = 0; cur = {}; tlast = t0; marks = []
while done_n < len(jobs):
    outs_ = eng.step()
    if not outs_ and not eng.has_unfinished_requests(): raise RuntimeError('engine idle')
    for o in outs_:
        cur[o.request_id] = len(o.outputs[0].token_ids)
        if not o.finished: continue
        rk = key(o.request_id); x, ids, k, sp = byid[rk]; done_n += 1
        g = list(o.outputs[0].token_ids); stop = bool(g) and g[-1] in (IM_END, tok.eos_token_id)
        pre = sum(1 for r in vllm113.V.PREEMPTED if r == o.request_id or r.startswith(rk + '-'))
        P = len(ids); Bb = None if lut is None else int(lut[P])
        row = dict(exp='E-0113', engine='v113-fake-evict', arm=arm, b=a.b, scorer=a.scorer, id=x['id'], idx=x['idx'], k=k, n_in=P, n_tokens=len(g),
                   cap=sp.max_tokens, hit_cap=not stop, finish=o.outputs[0].finish_reason, preempted=pre, B_b=Bb,
                   n_evict_rounds_expected=(0 if Bb is None else max(0, (len(g) - 1 - Bb) // 128)),
                   t_done=round(time.time() - t0, 1), gen_ids=g, text=tok.decode(g[:-1] if stop else g, skip_special_tokens=False),
                   gold=x.get('gold'), level=x.get('level'), subject=x.get('subject'))
        with open(fn, 'a') as f: f.write(json.dumps(row) + '\n')
    if a.max_sec and time.time() - t0 > a.max_sec:
        print(f'[run113] window {a.max_sec:.0f}s reached: finished {done_n}/{len(jobs)}', flush=True); break
    if time.time() - tlast > 30:
        tlast = time.time(); gen = sum(cur.values()); marks.append((round(tlast - t0, 1), gen))
        print(f'[run113] {tlast - t0:.0f}s gen {gen} ({gen / (tlast - t0):.0f} tok/s) finished {done_n}/{len(jobs)} stats {dict(vllm113.STATS)}', flush=True)
sec = time.time() - t0
rec = dict(arm=arm, finished=done_n, n=len(jobs), sec=sec, gen_tokens=sum(cur.values()), tok_s=sum(cur.values()) / sec, marks=marks, stats=dict(vllm113.STATS),
           vstats=dict(vllm113.V.STATS), max_seqs=a.max_seqs, mml=MML, gpu=torch.cuda.get_device_name(), host=os.uname().nodename)
open(f'{a.out}/timing_{arm}.jsonl', 'a').write(json.dumps(rec) + '\n')
print(f'[run113] done {arm}: {done_n}/{len(jobs)} {sec:.0f}s {rec["tok_s"]:.0f} tok/s stats {dict(vllm113.STATS)}', flush=True)
