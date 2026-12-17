"""E-0142 runner = copy of E-0128 code52/run131.py (K3 KV, DB7 fq125 state, same sampler / seeds / cap) + trace replay of the original gen_ids[:t0]
+ fp32 state dump / injection (hook142). --arm fp (rebuild pass, dump) | qq (carried state) | ff (inject fp dump) | live (no replay, free run)."""
import argparse, json, os, sys, time
os.environ.setdefault('VLLM_ENABLE_V1_MULTIPROCESSING', '0'); os.environ.setdefault('VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE', '0')
p = argparse.ArgumentParser()
p.add_argument('--arm', required=True, choices=['fp', 'qq', 'ff', 'live']); p.add_argument('--units', required=True)   # json [[id, k], ...]
p.add_argument('--out', required=True); p.add_argument('--tag', required=True); p.add_argument('--dump', default=''); p.add_argument('--load', default='')
p.add_argument('--trace-from', default='')   # setup check only: replay the gen_ids of this rows file instead of the original ones
p.add_argument('--t0', type=int, default=4096); p.add_argument('--extra', type=int, default=0)     # max_tokens = t0 + extra if extra > 0 (checks)
p.add_argument('--max-seqs', type=int, default=80); p.add_argument('--util', type=float, default=0.85)
a = p.parse_args()
os.environ['E111_LSTAR'] = '0'
RT = '/SSD/actquant_rloop/E-0128'
MODEL_DIR = '/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16'; PLAN = f'{RT}/p52/conv/plan_DB7.pt'
import sched121
MODEL = json.load(open(f'{RT}/code125/reservation.json'))['model']
SCH = sched121.Sched(MODEL, 'static', 'DB7', 1e4 * 1e6, W=sched121.uniform(3), fixed=6998368 + sched121.S118.SCR + sched121.S118.CONV)
import vllm111
import torch
import vllm121
vllm121.install('M', None, None, W=SCH.W)
import hook142 as H
H.install('fp' if a.arm == 'fp' else 'q', PLAN)
import fq125
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt
from transformers import AutoTokenizer
# vLLM's trace replay is replay-only (max_tokens := len(trace), stop tokens cleared). Here the trace forces the first t0 tokens and sampling goes on.
from vllm.v1.engine.input_processor import InputProcessor
assert hasattr(InputProcessor, '_normalize_trace_replay_params')
InputProcessor._normalize_trace_replay_params = lambda self, sampling_params, prompt_len: None
tok = AutoTokenizer.from_pretrained(MODEL_DIR)
IM_END = tok.convert_tokens_to_ids('<|im_end|>')
items = {x['id']: x for x in json.load(open('/SSD/actquant_rloop/E-0132/items/fresh120_p12.json'))}
orig = {(r['id'], r['k']): r for r in map(json.loads, open('/SSD/actquant_rloop/E-0132/acc52/P52DB7_pm.jsonl'))}
if a.trace_from: orig = {(r['id'], r['k']): dict(orig[(r['id'], r['k'])], gen_ids=r['gen_ids'], n_gen=r['n_gen']) for r in map(json.loads, open(a.trace_from))}
os.makedirs(a.out, exist_ok=True)
if a.dump: os.makedirs(a.dump, exist_ok=True)
fn_out = f'{a.out}/{a.tag}_pm.jsonl'; assert not os.path.exists(fn_out), fn_out
sname = lambda i, k: i.replace('|', '_').replace('/', '_') + f'_{k}.pt'
jobs = []
for i, k in json.load(open(a.units)):
    x = items[i]; o = orig[(i, k)]
    ids = tok(tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids
    assert len(ids) == o['n_in'] and o['n_gen'] > a.t0 and o['seed'] == 64000 + int(x['idx']) + k
    kw = {} if a.arm == 'live' else dict(trace_decode_token_ids=[int(t) for t in o['gen_ids'][:a.t0]])
    mt = a.t0 if a.arm == 'fp' else (a.t0 + a.extra if a.extra > 0 else 16384)
    sp = SamplingParams(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, max_tokens=mt, seed=o['seed'], stop_token_ids=[IM_END], skip_special_tokens=False, detokenize=False, **kw)
    jobs.append((x, ids, k, sp, o))
jobs.sort(key=lambda j: -len(j[1]))
byid = {f'e142r{n:04d}': j for n, j in enumerate(jobs)}
ERR = {}


def at_t0(b, slot):
    x, ids, k, sp, o = byid[b]
    if a.load:
        ERR[b] = H.inject(slot, torch.load(f'{a.load}/{sname(x["id"], k)}'))
    if a.dump:
        torch.save(H.read(slot), f'{a.dump}/{sname(x["id"], k)}'); H.R['dumped'] += 1


H.hook_sampler(a.t0, at_t0)
MML = (max(len(j[1]) + 16384 for j in jobs) + 16 + 1023) // 1024 * 1024
llm = LLM(model=MODEL_DIR, dtype='bfloat16', max_model_len=MML, gpu_memory_utilization=a.util, max_num_seqs=a.max_seqs, max_num_batched_tokens=MML,
          enable_prefix_caching=False, enable_chunked_prefill=False, mamba_ssm_cache_dtype='float32', seed=0, enable_trace_replay=a.arm != 'live',
          limit_mm_per_prompt={'image': 0, 'video': 0}, attention_backend='TRITON_ATTN', compilation_config={'cudagraph_mode': 'PIECEWISE'})
eng = llm.llm_engine
for rq, j in byid.items(): eng.add_request(rq, TokensPrompt(prompt_token_ids=j[1]), j[3])
t0 = time.time(); done_n = 0; cur = {}; tlast = t0
while done_n < len(jobs):
    outs_ = eng.step()
    if not outs_ and not eng.has_unfinished_requests(): raise RuntimeError('engine idle')
    for o_ in outs_:
        cur[o_.request_id] = len(o_.outputs[0].token_ids)
        if not o_.finished: continue
        b = o_.request_id.split('-')[0]; x, ids, k, sp, o = byid[b]; done_n += 1
        g = list(o_.outputs[0].token_ids); stop = bool(g) and g[-1] in (IM_END, tok.eos_token_id)
        pre = sum(1 for r in vllm111.PREEMPTED if r.split('-')[0] == b)
        assert H.R['count'][b] >= a.t0 and (not a.load or b in ERR), (b, H.R['count'][b])
        if a.arm != 'live': assert g[:a.t0] == o['gen_ids'][:a.t0], 'replayed prefix differs'
        row = dict(exp='E-0142', arm=a.tag, kv='K3', state='DB7', fq=True, s32=PLAN, M=0, T=SCH.T, sim=None, ran_on=torch.cuda.get_device_name(), contest='math', set='pm',
                   id=x['id'], idx=x['idx'], k=k, seed=sp.seed, n_in=len(ids), n_tokens=len(g), n_gen=len(g), cap=sp.max_tokens, hit_cap=not stop,
                   finish=o_.outputs[0].finish_reason, preempted=pre, t_done=round(time.time() - t0, 1), t0=a.t0, state_err=ERR.get(b),
                   orig_n_gen=o['n_gen'], orig_preempted=o['preempted'], same_prefix_after_t0=next((i for i, (u, v) in enumerate(zip(g[a.t0:], o['gen_ids'][a.t0:])) if u != v), min(len(g), o['n_gen']) - a.t0),
                   gen_ids=g, text=tok.decode(g[:-1] if stop else g, skip_special_tokens=False), bench='math', gold=x['gold'], level=x['level'], subject=x['subject'], prompt_len=len(ids))
        with open(fn_out, 'a') as f: f.write(json.dumps(row) + '\n')
    if time.time() - tlast > 60:
        tlast = time.time(); gen = sum(cur.values())
        print(f'[run142] {tlast - t0:.0f}s gen {gen} ({gen / (tlast - t0):.0f} tok/s) finished {done_n}/{len(jobs)} preempt {len(vllm111.PREEMPTED)} inj {H.R["injected"]} dump {H.R["dumped"]} mixed {H.R["mixed_calls"]}', flush=True)
print(f'[run142] done {a.tag}: {done_n}/{len(jobs)} {time.time() - t0:.0f}s preempt {len(vllm111.PREEMPTED)} inj {H.R["injected"]} dump {H.R["dumped"]} mixed {H.R["mixed_calls"]} fq {fq125.STATS} v121 {vllm121.STATS}', flush=True)
