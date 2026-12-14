"""E-0118 p4 runner: RULER-hard long-input instances of E-0106 (seed 106106, 50 per task and length) through the E-0118 arms at a per-sequence
cap M, prompt protection OFF (vllm118L). = run118.py's engine set-up (same LLM() arguments, sched118 schedule, s32_118 fp32-head path) with:
  - items: E-0106 results/raw/items/<task>@<len>.json; prompt = E-0099 tasks99.template (chat template, enable_thinking = item 'think' (False),
    + the RULER answer prefix), ids checked against the item's own n_in;
  - greedy (temperature 0), max_tokens = the item's RULER output budget, stop = <|im_end|> / eos (E-0106 base stops);
  - KV schedule sched118.Sched(sched_arm, M); fallback budget N = Sched.Bb(0) (one total budget, vllm118L);
  - every row carries the deterministic ledger trajectory of feas118p4.traj (prompt tokens evicted, rounds, ledger peak).
  python run118L.py --arm PK|SPK [--sched-arm S20 --s32 plans/plan_S20.pt] --mb 160 --cells ru_mk3@16k,... --out D --tag T"""
import argparse, json, os, sys, time
os.environ.setdefault('VLLM_ENABLE_V1_MULTIPROCESSING', '0'); os.environ.setdefault('VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE', '0')
p = argparse.ArgumentParser()
p.add_argument('--arm', required=True, choices=['PK', 'SPK', 'PKref']); p.add_argument('--mb', type=float, required=True); p.add_argument('--s32', default=''); p.add_argument('--sched-arm', default='')
p.add_argument('--cells', required=True); p.add_argument('--items-dir', default='/SSD/actquant_rloop/work/rloop/experiments/E-0106/results/raw/items')
p.add_argument('--out', required=True); p.add_argument('--tag', default=''); p.add_argument('--n', type=int, default=0); p.add_argument('--per-cell', type=int, default=0)
p.add_argument('--util', type=float, default=0.8); p.add_argument('--max-seqs', type=int, default=32)
p.add_argument('--res', default='/SSD/actquant_rloop/E-0118/code/reservation.json')
p.add_argument('--model', default='/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16'); p.add_argument('--attn', default='TRITON_ATTN')
a = p.parse_args()
os.environ['E111_LSTAR'] = '0'
import sched118, feas118p4
SCH = sched118.Sched(json.load(open(a.res))['model'], a.sched_arm or a.arm.replace('PKref', 'PK'), a.mb * 1e6); N = SCH.Bb(0)
os.environ['E111_PK'] = json.dumps(dict(bits=[8, 4, 2], T={str(l): SCH.T for l in range(8)}))
import vllm111
import torch
if a.s32:
    import s32_118; kd = f'{a.out}/e67_{os.path.basename(a.s32)[:-3]}'; os.makedirs(f'{kd}/results', exist_ok=True)
    s32_118.kernel_plan(a.s32, f'{kd}/results/gga_plan.pt'); vllm111.E67 = kd; s32_118.capture()
import vllm118L
if a.arm == 'PKref': vllm111.install('PK')                                # known-answer reference: vllm111 PK path alone (no vllm113 / vllm118L hook)
else: vllm118L.install(a.arm, N, SCH.T[2])
if a.s32: s32_118.install(a.s32)
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(a.model)
IM_END = tok.convert_tokens_to_ids('<|im_end|>')
LBL = os.path.basename(a.s32)[5:-3] if a.s32 else {'SPK': 'S-9'}.get(a.arm, a.arm)
tagn = f'_{a.tag}' if a.tag else ''
os.makedirs(a.out, exist_ok=True); fn = f'{a.out}/{LBL}{tagn}.jsonl'
done = {json.loads(l)['id'] for l in open(fn)} if os.path.exists(fn) else set()
jobs = []
for cell in a.cells.split(','):
    for x in json.load(open(f'{a.items_dir}/{cell}.json'))[:a.per_cell or None]:
        if x['id'] in done: continue
        text = tok.apply_chat_template(x['messages'], tokenize=False, add_generation_prompt=True, enable_thinking=x['think']) + x['prefix']   # = tasks99.template
        ids = tok(text, add_special_tokens=False).input_ids
        assert len(ids) == int(x['n_in']), (x['id'], len(ids), x['n_in'])
        sp = SamplingParams(temperature=0.0, max_tokens=int(x['cap']), stop_token_ids=[IM_END, tok.eos_token_id], skip_special_tokens=False, detokenize=False)
        jobs.append((cell, x, ids, sp))
jobs.sort(key=lambda j: -len(j[2]))
if a.n: jobs = jobs[:a.n]
if not jobs: print('[run118L] nothing to do', flush=True); sys.exit(0)
MML = (max(len(j[2]) + j[3].max_tokens for j in jobs) + 16 + 1023) // 1024 * 1024
print(f'[run118L] arm {LBL} M {a.mb} sched {SCH.info()} N {N} jobs {len(jobs)} MML {MML} max_seqs {a.max_seqs} util {a.util}', flush=True)
llm = LLM(model=a.model, dtype='bfloat16', max_model_len=MML, gpu_memory_utilization=a.util, max_num_seqs=a.max_seqs, max_num_batched_tokens=MML,
          enable_prefix_caching=False, enable_chunked_prefill=False, mamba_ssm_cache_dtype='float32', seed=0,
          limit_mm_per_prompt={'image': 0, 'video': 0}, attention_backend=a.attn, compilation_config={'cudagraph_mode': 'PIECEWISE'})
if a.s32: __import__('s32_118').S['live'] = True
eng = llm.llm_engine; byid = {}
for n, j in enumerate(jobs):
    eng.add_request(f'p4r{n}', TokensPrompt(prompt_token_ids=j[2]), j[3]); byid[f'p4r{n}'] = j
def key(rid):
    if rid in byid: return rid
    return next(k for k in byid if rid.startswith(k + '-') or k.startswith(rid + '-'))
import vllm113
t0 = time.time(); done_n = 0; tlast = t0; ntok_in = 0; ntok_gen = 0
while done_n < len(jobs):
    outs_ = eng.step()
    if not outs_ and not eng.has_unfinished_requests(): raise RuntimeError('engine idle')
    for o in outs_:
        if not o.finished: continue
        rk = key(o.request_id); cell, x, ids, sp = byid[rk]; done_n += 1
        g = list(o.outputs[0].token_ids); stop = bool(g) and g[-1] in (IM_END, tok.eos_token_id)
        pre = sum(1 for r in vllm111.PREEMPTED if r == o.request_id or r.startswith(rk + '-'))
        tr = feas118p4.traj(SCH, N, len(ids), len(g))
        row = dict(exp='E-0118', probe='p4', arm=LBL, sched_arm=SCH.arm, s32=a.s32 or None, M=int(a.mb * 1e6), T=SCH.T, N=N, cell=cell, task=cell.split('@')[0],
                   L=cell.split('@')[1], id=x['id'], doc=x['doc'], n_in=len(ids), n_gen=len(g), cap=sp.max_tokens, hit_cap=not stop,
                   finish=o.outputs[0].finish_reason, preempted=pre, width_prompt_end=SCH.width(len(ids)), evicted_prompt=tr['evicted'],
                   evict_rounds=tr['rounds'], ledger_peak=tr['peak'], over_M=tr['peak'] > SCH.M, t_done=round(time.time() - t0, 1),
                   gen_ids=g, text=tok.decode(g[:-1] if stop else g, skip_special_tokens=False), ran_on=torch.cuda.get_device_name())
        ntok_in += len(ids); ntok_gen += len(g)
        assert vllm118L.V118.STATS['over_rows'] == 0, vllm118L.V118.STATS
        with open(fn, 'a') as f: f.write(json.dumps(row) + '\n')
    if time.time() - tlast > 60:
        tlast = time.time()
        print(f'[run118L] {tlast - t0:.0f}s finished {done_n}/{len(jobs)} in {ntok_in} gen {ntok_gen} p4 {vllm118L.STATS} e113 {vllm113.STATS}', flush=True)
sec = time.time() - t0
rec = dict(arm=LBL, tag=a.tag, M=a.mb, cells=a.cells, finished=done_n, n=len(jobs), sec=sec, in_tokens=ntok_in, gen_tokens=ntok_gen, N=N, T=SCH.T,
           p4=vllm118L.STATS, e113=vllm113.STATS, e118=vllm118L.V118.STATS, stats=dict(vllm111.STATS), s32=__import__('s32_118').STATS if a.s32 else None,
           sim_evicted=None, gpu=torch.cuda.get_device_name(), util=a.util, max_seqs=a.max_seqs)
open(f'{a.out}/timing_{LBL}{tagn}.jsonl', 'a').write(json.dumps(rec) + '\n')
print(f'[run118L] done {LBL}{tagn}: {done_n}/{len(jobs)} {sec:.0f}s in {ntok_in} gen {ntok_gen} p4 {vllm118L.STATS}', flush=True)
