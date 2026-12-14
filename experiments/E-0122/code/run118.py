"""E-0118 p1 runner (p2: --s32 plan + --sched-arm S20|S30 = the SPK-S20 / SPK-S30 arms; rows labelled by the plan name) = COPY of gen118.py (= E-0120 gen120 = E-0111 run111b + mathtrain prompts) with arms PK / SPK at a per-sequence cap M
(sched118: one KV schedule per arm x M, SnapKV-D fallback B_b per prompt length) and the reference arms A0 / PKref (vllm111 PK path alone, no
vllm113 hook; for the fallback-never-fires known-answer). Every row carries M, B_b, feasibility, the ledger peak of its realized trajectory and
the fallback flag; the run refuses to write rows if the run-time over-cap check fires (vllm118.STATS over_rows > 0).
  python run118.py --arm PK|SPK|PKref|A0 --mb 64 --items F --out D [--ids-file F] [--shard i/n] [--k 0,1,2] [--seed-base 64000] [--nolut]"""
import argparse, json, os, sys, time
os.environ.setdefault('VLLM_ENABLE_V1_MULTIPROCESSING', '0'); os.environ.setdefault('VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE', '0')
p = argparse.ArgumentParser()
p.add_argument('--arm', required=True, choices=['A0', 'PK', 'SPK', 'PKref']); p.add_argument('--mb', type=float, default=0); p.add_argument('--nolut', action='store_true'); p.add_argument('--s32', default=''); p.add_argument('--sched-arm', default=''); p.add_argument('--items', required=True); p.add_argument('--out', required=True)
p.add_argument('--ids-file', default=''); p.add_argument('--shard', default=''); p.add_argument('--k', default='0,1'); p.add_argument('--seed-base', type=int, default=64000)
p.add_argument('--cap', type=int, default=16384); p.add_argument('--tag', default=''); p.add_argument('--util', type=float, default=0.85); p.add_argument('--max-seqs', type=int, default=96)
p.add_argument('--res', default='/SSD/actquant_rloop/E-0118/code/reservation.json'); p.add_argument('--pm', default='')
p.add_argument('--model', default='/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16'); p.add_argument('--attn', default='TRITON_ATTN'); p.add_argument('--n', type=int, default=0)
a = p.parse_args()
RES = json.load(open(a.res))['math']; LSTAR = 0; arm_res = {}
os.environ['E111_LSTAR'] = '0'
import sched118
SCH = None
if a.arm != 'A0':
    SCH = sched118.Sched(json.load(open(a.res))['model'], a.sched_arm or ('SPK' if a.arm == 'SPK' else 'PK'), a.mb * 1e6)
    os.environ['E111_PK'] = json.dumps(dict(bits=[8, 4, 2], T={str(l): SCH.T for l in range(8)}))
import vllm111
if a.arm == 'A0': vllm111.install('A0')
elif a.arm == 'PKref': vllm111.install('PK')
import torch
LUT = None
if a.arm in ('PK', 'SPK'):
    LUT = None if a.nolut else torch.tensor([SCH.Bb(P) if SCH.Bb(P) >= 128 else 128 for P in range(2048)], dtype=torch.int64, device='cuda')
    if a.s32:                                                           # S-20 / S-30 plan with fp32 heads (s32_118): kernel plan 32 -> 16 + fp32 shadow
        import s32_118; kd = f'{a.out}/e67_{os.path.basename(a.s32)[:-3]}'; os.makedirs(f'{kd}/results', exist_ok=True)
        s32_118.kernel_plan(a.s32, f'{kd}/results/gga_plan.pt'); vllm111.E67 = kd; s32_118.capture()
    import vllm118; vllm118.install(a.arm, LUT)
    if a.s32: s32_118.install(a.s32)
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt
from transformers import AutoTokenizer
from tasks_tmpl import template
tok = AutoTokenizer.from_pretrained(a.model)
IM_END = tok.convert_tokens_to_ids('<|im_end|>')
KS = [int(k) for k in a.k.split(',')]
keep = set(json.load(open(a.ids_file))) if a.ids_file else None
items = []
for fi in a.items.split(','):
    for x in json.load(open(fi)):
        if keep is None or x['id'] in keep: items.append(x)
items.sort(key=lambda x: x['id'])
if a.shard:
    i, n = map(int, a.shard.split('/')); items = items[i::n]
tagn = f'_{a.tag}' if a.tag else ''
LBL = os.path.basename(a.s32)[5:-3] if a.s32 else a.arm                 # p2: rows of the fp32-head plans are labelled S20 / S30 / ALL32 (file names keep arm + tag)
os.makedirs(a.out, exist_ok=True)
jobs = []
for x in items:
    if x['id'].startswith(('math|', 'mathtrain|')):
        s = 'pm'; ids = tok(tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids
    else:
        s = 'pz'; ids = tok(template(tok, x), add_special_tokens=False).input_ids
    assert len(ids) < 2048
    for k in KS:
        sp = SamplingParams(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, max_tokens=a.cap, seed=a.seed_base + int(x['idx']) + k, stop_token_ids=[IM_END],
                            skip_special_tokens=False, detokenize=False)
        jobs.append((s, f'{a.out}/{a.arm}{tagn}_{s}.jsonl', x, ids, k, sp))
jobs.sort(key=lambda j: -len(j[3]))
if a.n: jobs = jobs[:a.n]
done = {}
for fn in {j[1] for j in jobs}:
    if os.path.exists(fn): done[fn] = {(json.loads(l)['id'], json.loads(l).get('k', 0)) for l in open(fn)}
jobs = [j for j in jobs if (j[2]['id'], j[4]) not in done.get(j[1], set())]
if not jobs: print('[run111b] nothing to do', flush=True); sys.exit(0)
MML = (max(len(j[3]) + j[5].max_tokens for j in jobs) + 16 + 1023) // 1024 * 1024
print(f'[run111b] arm {a.arm} items {len(items)} R {RES["R"]} LSTAR {LSTAR} PK {os.environ.get("E111_PK")} jobs {len(jobs)} MML {MML} max_seqs {a.max_seqs} pm {a.pm}', flush=True)
llm = LLM(model=a.model, dtype='bfloat16', max_model_len=MML, gpu_memory_utilization=a.util, max_num_seqs=a.max_seqs, max_num_batched_tokens=MML,
          enable_prefix_caching=False, enable_chunked_prefill=False, mamba_ssm_cache_dtype='float32', seed=0,
          limit_mm_per_prompt={'image': 0, 'video': 0}, attention_backend=a.attn, compilation_config={'cudagraph_mode': 'PIECEWISE'})
if a.s32: __import__('s32_118').S['live'] = True                       # p3: end of vLLM init (E118_S32_SKIPINIT=1 only changes the init dummy runs)
eng = llm.llm_engine; byid = {}
for n, j in enumerate(jobs):
    eng.add_request(f'e111b{n}', TokensPrompt(prompt_token_ids=j[3]), j[5]); byid[f'e111b{n}'] = j
def key(rid):
    if rid in byid: return rid
    return next(k for k in byid if rid.startswith(k + '-') or k.startswith(rid + '-'))
t0 = time.time(); done_n = 0; cur = {}; tlast = t0
while done_n < len(jobs):
    outs_ = eng.step()
    if not outs_ and not eng.has_unfinished_requests(): raise RuntimeError('engine idle')
    for o in outs_:
        cur[o.request_id] = len(o.outputs[0].token_ids)
        if not o.finished: continue
        rk = key(o.request_id); s_, fn, x, ids, k, sp = byid[rk]; done_n += 1
        g = list(o.outputs[0].token_ids); stop = bool(g) and g[-1] in (IM_END, tok.eos_token_id)
        pre = sum(1 for r in vllm111.PREEMPTED if r == o.request_id or r.startswith(rk + '-'))
        sim = SCH.simulate(len(ids), len(g)) if (SCH is not None and LUT is not None) else None
        row = dict(exp='E-0118', engine='v118-fake-' + a.arm, arm=LBL + tagn, s32=a.s32 or None, sched_arm=SCH.arm if SCH else None, M=int(a.mb * 1e6), T=SCH.T if SCH else None, sim=sim, ran_on=torch.cuda.get_device_name(), contest='math', R=RES['R'], set=s_, id=x['id'], idx=x['idx'], k=k, seed=sp.seed,
                   lstar=LSTAR, pm=False, n_in=len(ids), n_tokens=len(g), n_gen=len(g),
                   cap=sp.max_tokens, hit_cap=not stop, finish=o.outputs[0].finish_reason, preempted=pre, switched=bool(LSTAR) and len(ids) + len(g) >= LSTAR,
                   t_done=round(time.time() - t0, 1), gen_ids=g, text=tok.decode(g[:-1] if stop else g, skip_special_tokens=False))
        if s_ == 'pm': row.update(bench='math', gold=x['gold'], level=x['level'], subject=x['subject'], prompt_len=len(ids))
        else: row.update(size=x['meta']['size'], doc=x['doc'])
        if a.arm in ('PK', 'SPK') and LUT is not None:
            import vllm118; assert vllm118.STATS['over_rows'] == 0, vllm118.STATS
        with open(fn, 'a') as f: f.write(json.dumps(row) + '\n')
    if time.time() - tlast > 60:
        tlast = time.time(); gen = sum(cur.values())
        print(f'[run118] {tlast - t0:.0f}s gen {gen} ({gen / (tlast - t0):.0f} tok/s) finished {done_n}/{len(jobs)} stats {dict(vllm111.STATS)} e113 {__import__("vllm113").STATS if a.arm in ("PK", "SPK") else None}', flush=True)
sec = time.time() - t0
rec = dict(arm=LBL, tag=a.tag, shard=a.shard, finished=done_n, n=len(jobs), sec=sec, gen_tokens=sum(cur.values()), stats=dict(vllm111.STATS), e113=__import__('vllm113').STATS if a.arm in ('PK', 'SPK') else None, e118=__import__('vllm118').STATS if a.arm in ('PK', 'SPK') else None, s32=__import__('s32_118').STATS if a.s32 else None, gpu=torch.cuda.get_device_name())
open(f'{a.out}/timing_{a.arm}{tagn}_{a.shard.replace("/", "of") or "all"}.jsonl', 'a').write(json.dumps(rec) + '\n')
print(f'[run111b] done {a.arm}{tagn}: {done_n}/{len(jobs)} {sec:.0f}s stats {dict(vllm111.STATS)}', flush=True)
