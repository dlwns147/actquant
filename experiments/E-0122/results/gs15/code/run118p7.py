"""E-0118 p7 runner: RULER at 64K / 128K (items118p7, seed 106106) through A0 and the E-0118 arms at a per-sequence cap M, prompt protection
OFF. = run118L.py (p4; same LLM() arguments, sched118 thresholds, vllm118L fallback, s32_118 fp32-head path, greedy, RULER output budget, stops)
with these changes only:
  - Sched7 (feas118p7): sched118.Sched with Bb's search range 2^20 instead of 2^16 (N > 65,536 tokens from 768 MB up);
  - arm A0 (bf16 KV + fp32 state, no cap, no hooks other than vllm111.install('A0') as run118.py);
  - items: <items-dir>/<task>@<L>.json, an index window [lo, hi) per cell (screen = 50..59 of the 60-instance candidate files);
  - per-row prefill timing: wall time of every engine step that ran a prefill (one long prompt per step: max_num_batched_tokens = MML), and the
    transient GPU peak above the post-init allocation (torch.cuda.max_memory_allocated after reset at init; the vLLM KV / state pool is
    preallocated at init and not in this number).
Prefill = one forward over the whole prompt (chunked prefill OFF, as p4): the prompt KV sits in vLLM's bf16 blocks until the first decode step,
then the first compaction (classic SnapKV, obs = last 32 prompt queries) cuts it to N; the ledger counts the streaming steady state (p4 rule).
  python run118p7.py --arm A0|PK|SPK [--sched-arm S20 --s32 plans/plan_S20.pt] --mb 512 --cells ru_mk3@64k,... --out D --tag T"""
import argparse, json, os, sys, time
os.environ.setdefault('VLLM_ENABLE_V1_MULTIPROCESSING', '0'); os.environ.setdefault('VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE', '0')
p = argparse.ArgumentParser()
p.add_argument('--arm', required=True, choices=['A0', 'PK', 'SPK', 'PKref']); p.add_argument('--mb', type=float, default=0); p.add_argument('--s32', default=''); p.add_argument('--sched-arm', default='')
p.add_argument('--cells', required=True); p.add_argument('--items-dir', default='/SSD/actquant_rloop/E-0118/items/p7')
p.add_argument('--lo', type=int, default=0); p.add_argument('--hi', type=int, default=50)
p.add_argument('--out', required=True); p.add_argument('--tag', default=''); p.add_argument('--n', type=int, default=0)
p.add_argument('--util', type=float, default=0.8); p.add_argument('--max-seqs', type=int, default=32)
p.add_argument('--res', default='/SSD/actquant_rloop/E-0118/code/reservation.json')
p.add_argument('--model', default='/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16'); p.add_argument('--attn', default='TRITON_ATTN')
a = p.parse_args()
os.environ['E111_LSTAR'] = '0'
import feas118p4, feas118p7
A0 = a.arm == 'A0'
if not A0:
    SCH = feas118p7.Sched7(json.load(open(a.res))['model'], a.sched_arm or a.arm.replace('PKref', 'PK'), a.mb * 1e6); N = SCH.Bb(0)
    os.environ['E111_PK'] = json.dumps(dict(bits=[8, 4, 2], T={str(l): SCH.T for l in range(8)}))
import vllm111
import torch
if a.s32:
    import s32_118; kd = f'{a.out}/e67_{os.path.basename(a.s32)[:-3]}_{a.tag}'; os.makedirs(f'{kd}/results', exist_ok=True)
    s32_118.kernel_plan(a.s32, f'{kd}/results/gga_plan.pt'); vllm111.E67 = kd; s32_118.capture()
import vllm118L
if A0: vllm111.install('A0')
elif a.arm == 'PKref': vllm111.install('PK')
else: vllm118L.install(a.arm, N, SCH.T[2])
if a.s32: s32_118.install(a.s32)
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(a.model)
IM_END = tok.convert_tokens_to_ids('<|im_end|>')
LBL = 'A0' if A0 else (os.path.basename(a.s32)[5:-3] if a.s32 else {'SPK': 'S-9'}.get(a.arm, a.arm))
tagn = f'_{a.tag}' if a.tag else ''
os.makedirs(a.out, exist_ok=True); fn = f'{a.out}/{LBL}{tagn}.jsonl'
done = {json.loads(l)['id'] for l in open(fn)} if os.path.exists(fn) else set()
jobs = []
for cell in a.cells.split(','):
    for x in json.load(open(f'{a.items_dir}/{cell}.json'))[a.lo:a.hi]:
        if x['id'] in done: continue
        text = tok.apply_chat_template(x['messages'], tokenize=False, add_generation_prompt=True, enable_thinking=x['think']) + x['prefix']   # = tasks99.template
        ids = tok(text, add_special_tokens=False).input_ids
        assert len(ids) == int(x['n_in']), (x['id'], len(ids), x['n_in'])
        sp = SamplingParams(temperature=0.0, max_tokens=int(x['cap']), stop_token_ids=[IM_END, tok.eos_token_id], skip_special_tokens=False, detokenize=False)
        jobs.append((cell, x, ids, sp))
jobs.sort(key=lambda j: -len(j[2]))
if a.n: jobs = jobs[:a.n]
if not jobs: print('[run118p7] nothing to do', flush=True); sys.exit(0)
MML = (max(len(j[2]) + j[3].max_tokens for j in jobs) + 16 + 1023) // 1024 * 1024
print(f'[run118p7] arm {LBL} M {a.mb} sched {None if A0 else SCH.info()} N {None if A0 else N} jobs {len(jobs)} MML {MML} max_seqs {a.max_seqs} util {a.util}', flush=True)
llm = LLM(model=a.model, dtype='bfloat16', max_model_len=MML, gpu_memory_utilization=a.util, max_num_seqs=a.max_seqs, max_num_batched_tokens=MML,
          enable_prefix_caching=False, enable_chunked_prefill=False, mamba_ssm_cache_dtype='float32', seed=0,
          limit_mm_per_prompt={'image': 0, 'video': 0}, attention_backend=a.attn, compilation_config={'cudagraph_mode': 'PIECEWISE'})
if a.s32: __import__('s32_118').S['live'] = True
torch.cuda.synchronize(); alloc0 = torch.cuda.memory_allocated(); torch.cuda.reset_peak_memory_stats()
eng = llm.llm_engine; byid = {}
for n, j in enumerate(jobs):
    eng.add_request(f'p7r{n}', TokensPrompt(prompt_token_ids=j[2]), j[3]); byid[f'p7r{n}'] = j
def key(rid):
    if rid in byid: return rid
    return next(k for k in byid if rid.startswith(k + '-') or k.startswith(rid + '-'))
import vllm113
t0 = time.time(); done_n = 0; tlast = t0; ntok_in = 0; ntok_gen = 0
seen = set(); pre_sec = {}; pre_steps = 0; pre_tok = 0; pre_wall = 0.0
while done_n < len(jobs):
    ts = time.time(); outs_ = eng.step(); dt = time.time() - ts
    if not outs_ and not eng.has_unfinished_requests(): raise RuntimeError('engine idle')
    new = [o for o in outs_ if key(o.request_id) not in seen]
    if new:                                                              # this step ran the prefill of these rows (first output token)
        pre_steps += 1; pre_wall += dt
        for o in new:
            rk = key(o.request_id); seen.add(rk); pre_sec[rk] = (dt, len(new)); pre_tok += len(byid[rk][2])
    for o in outs_:
        if not o.finished: continue
        rk = key(o.request_id); cell, x, ids, sp = byid[rk]; done_n += 1
        g = list(o.outputs[0].token_ids); stop = bool(g) and g[-1] in (IM_END, tok.eos_token_id)
        pre = sum(1 for r in vllm111.PREEMPTED if r == o.request_id or r.startswith(rk + '-'))
        row = dict(exp='E-0118', probe='p7', arm=LBL, cell=cell, task=cell.split('@')[0], L=cell.split('@')[1], id=x['id'], doc=x['doc'],
                   n_in=len(ids), n_gen=len(g), cap=sp.max_tokens, hit_cap=not stop, finish=o.outputs[0].finish_reason, preempted=pre,
                   prefill_step_sec=round(pre_sec.get(rk, (None, 0))[0] or -1, 3), prefill_step_rows=pre_sec.get(rk, (None, 0))[1],
                   t_done=round(time.time() - t0, 1), gen_ids=g, text=tok.decode(g[:-1] if stop else g, skip_special_tokens=False),
                   ran_on=torch.cuda.get_device_name())
        if not A0:
            tr = feas118p4.traj(SCH, N, len(ids), len(g))
            row.update(sched_arm=SCH.arm, s32=a.s32 or None, M=int(a.mb * 1e6), T=SCH.T, N=N, width_prompt_end=SCH.width(len(ids)),
                       evicted_prompt=tr['evicted'], evict_rounds=tr['rounds'], ledger_peak=tr['peak'], over_M=tr['peak'] > SCH.M)
            assert vllm118L.V118.STATS['over_rows'] == 0, vllm118L.V118.STATS
        ntok_in += len(ids); ntok_gen += len(g)
        with open(fn, 'a') as f: f.write(json.dumps(row) + '\n')
    if time.time() - tlast > 60:
        tlast = time.time()
        print(f'[run118p7] {tlast - t0:.0f}s finished {done_n}/{len(jobs)} in {ntok_in} gen {ntok_gen} prefill {pre_tok / max(pre_wall, 1e-9):.0f} tok/s '
              f'p4 {vllm118L.STATS} e113 {vllm113.STATS}', flush=True)
sec = time.time() - t0
rec = dict(arm=LBL, tag=a.tag, M=a.mb, cells=a.cells, lo=a.lo, hi=a.hi, finished=done_n, n=len(jobs), sec=sec, in_tokens=ntok_in, gen_tokens=ntok_gen,
           prefill_steps=pre_steps, prefill_tokens=pre_tok, prefill_wall=pre_wall, prefill_tok_s=pre_tok / max(pre_wall, 1e-9),
           gpu_peak_extra=torch.cuda.max_memory_allocated() - alloc0, gpu_alloc_init=alloc0, MML=MML,
           N=None if A0 else N, T=None if A0 else SCH.T, p4=vllm118L.STATS, e113=vllm113.STATS, e118=vllm118L.V118.STATS, stats=dict(vllm111.STATS),
           s32=__import__('s32_118').STATS if a.s32 else None, gpu=torch.cuda.get_device_name(), util=a.util, max_seqs=a.max_seqs)
open(f'{a.out}/timing_{LBL}{tagn}.jsonl', 'a').write(json.dumps(rec) + '\n')
print(f'[run118p7] done {LBL}{tagn}: {done_n}/{len(jobs)} {sec:.0f}s in {ntok_in} gen {ntok_gen} prefill {rec["prefill_tok_s"]:.0f} tok/s '
      f'peak+ {rec["gpu_peak_extra"] / 2**30:.1f} GiB p4 {vllm118L.STATS}', flush=True)
