"""E-0127 p1 runner (generation mode only) = run121.py's prompts / sampler / seeds / engine settings with the ONLINE ladder instead of a static schedule.
  --start-kv 4|3|2 (KIVI g128 from token 0, per-request unit widths from the table) | 0 (bf16 KV, no ladder KV cuts: vllm111 NONE path)
  --ladder <ladder127.json> --mb <M MB> : per request, before each step, cuts while the byte ledger of the next step > M (ctl127). --mb 0 = never cut (no cap hit).
  --nocut-state : the controller skips state cuts (a ladder that never cuts state = K-only); --nocut-kv likewise; --max-cuts N : stop the ladder after N cuts (tests).
  --force-at <L> : known-answer: every request takes cuts as if M were tiny from cached length L on (the first --max-cuts cuts at that length).
Rows: run121 fields + ladder fields (cut index at the end, kv / state cuts, exhausted, ledger peak)."""
import argparse, json, os, sys, time
os.environ.setdefault('VLLM_ENABLE_V1_MULTIPROCESSING', '0'); os.environ.setdefault('VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE', '0')
p = argparse.ArgumentParser()
p.add_argument('--start-kv', type=int, default=4); p.add_argument('--ladder', default=''); p.add_argument('--mb', type=float, default=0); p.add_argument('--items', required=True)
p.add_argument('--out', required=True); p.add_argument('--k', default='0'); p.add_argument('--seed-base', type=int, default=64000); p.add_argument('--cap', type=int, default=16384)
p.add_argument('--tag', default=''); p.add_argument('--util', type=float, default=0.85); p.add_argument('--max-seqs', type=int, default=96); p.add_argument('--n', type=int, default=0)
p.add_argument('--nocut-state', action='store_true'); p.add_argument('--nocut-kv', action='store_true'); p.add_argument('--max-cuts', type=int, default=0)
p.add_argument('--force-at', type=int, default=0); p.add_argument('--calib', default='calib118.pt'); p.add_argument('--res', default='code/reservation.json')
p.add_argument('--model', default='/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16'); p.add_argument('--attn', default='TRITON_ATTN')
a = p.parse_args()
os.environ['E111_LSTAR'] = '0'
import torch
import vllm111
import vllm121, vllm127, ctl127
MODEL = json.load(open(a.res))['model']
if a.start_kv:
    sched121 = __import__('sched121')
    vllm121.install('M', None, None, W=sched121.uniform(a.start_kv))
else:
    vllm121.install('NONE', None, None)
vllm127.install(a.start_kv, a.calib)
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(a.model); IM_END = tok.convert_tokens_to_ids('<|im_end|>')
LBL = a.tag or f'L{a.start_kv}-{int(a.mb)}'
os.makedirs(a.out, exist_ok=True)
KS = [int(k) for k in a.k.split(',')]
items = [x for fi in a.items.split(',') for x in json.load(open(fi))]; items.sort(key=lambda x: x['id'])
jobs = []
for x in items:
    ids = tok(tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids
    assert len(ids) < 2048
    for k in KS:
        sp = SamplingParams(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, max_tokens=a.cap, seed=a.seed_base + int(x['idx']) + k, stop_token_ids=[IM_END], skip_special_tokens=False, detokenize=False)
        jobs.append((f'{a.out}/{LBL}_pm.jsonl', x, ids, k, sp))
jobs.sort(key=lambda j: -len(j[2]))
if a.n: jobs = jobs[:a.n]
fn0 = f'{a.out}/{LBL}_pm.jsonl'
if os.path.exists(fn0): os.remove(fn0)
MML = (max(len(j[2]) + j[4].max_tokens for j in jobs) + 16 + 1023) // 1024 * 1024
print(f'[run127] {LBL} start_kv {a.start_kv} M {a.mb} ladder {a.ladder} jobs {len(jobs)} MML {MML}', flush=True)
llm = LLM(model=a.model, dtype='bfloat16', max_model_len=MML, gpu_memory_utilization=a.util, max_num_seqs=a.max_seqs, max_num_batched_tokens=MML, enable_prefix_caching=False,
          enable_chunked_prefill=False, mamba_ssm_cache_dtype='float32', seed=0, async_scheduling=(os.environ.get('E127_ASYNC', '0') == '1'), limit_mm_per_prompt={'image': 0, 'video': 0}, attention_backend=a.attn, compilation_config={'cudagraph_mode': 'PIECEWISE'})
eng = llm.llm_engine; byid = {}
ctl = None
if a.ladder:
    lad = json.load(open(a.ladder)); steps = lad['steps']
    if a.nocut_state: steps = [s for s in steps if s['kind'] != 'state']
    if a.nocut_kv: steps = [s for s in steps if s['kind'] != 'kv']
    if a.max_cuts: steps = steps[:a.max_cuts]
    ctl = ctl127.Ctl(eng, dict(steps=steps), (a.mb if a.mb > 0 else 1) * 1e6 if not a.force_at else 10 ** 15, a.start_kv, 32)
    if a.mb <= 0 and not a.force_at: ctl.M = 10 ** 15
    ctl.force_at = a.force_at; ctl.force_n = a.max_cuts or 10**9
for n, j in enumerate(jobs):
    rq = f'e127r{n}'; eng.add_request(rq, TokensPrompt(prompt_token_ids=j[2]), j[4]); byid[rq] = j
def key(rid):
    if rid in byid: return rid
    return next(k for k in byid if rid.startswith(k + '-') or k.startswith(rid + '-'))
t0 = time.time(); done_n = 0; cur = {}; tlast = t0; ntok = 0
while done_n < len(jobs):
    if ctl is not None: ctl.before_step()
    outs_ = eng.step()
    if not outs_ and not eng.has_unfinished_requests(): raise RuntimeError('engine idle')
    for o in outs_:
        cur[o.request_id] = len(o.outputs[0].token_ids)
        if not o.finished: continue
        rk = key(o.request_id); fn, x, ids, k, sp = byid[rk]; done_n += 1
        g = list(o.outputs[0].token_ids); stop = bool(g) and g[-1] in (IM_END, tok.eos_token_id)
        pre = sum(1 for r in vllm111.PREEMPTED if r == o.request_id or r.startswith(rk + '-'))
        cr = ctl.R.get(o.request_id) if ctl else None
        if ctl is not None and cr is None: cr = next((v for kk, v in ctl.R.items() if kk.startswith(rk + '-') or rk.startswith(kk + '-')), None)
        row = dict(exp='E-0127', engine='v127-fake', arm=LBL, start_kv=a.start_kv, M=int(a.mb * 1e6), ran_on=torch.cuda.get_device_name(), contest='math', id=x['id'], idx=x['idx'], k=k, seed=sp.seed,
                   n_in=len(ids), n_tokens=len(g), n_gen=len(g), cap=sp.max_tokens, hit_cap=not stop, finish=o.outputs[0].finish_reason, preempted=pre, t_done=round(time.time() - t0, 1),
                   gen_ids=g, text=tok.decode(g[:-1] if stop else g, skip_special_tokens=False), bench='math', gold=x['gold'], level=x['level'], subject=x['subject'], prompt_len=len(ids),
                   ladder_ptr=cr['ptr'] if cr else 0, n_kv_cuts=cr['nkv'] if cr else 0, n_state_cuts=cr['nst'] if cr else 0, cut_hit=bool(cr and cr['ptr'] > 0),
                   exhausted=bool(cr and cr['exhausted']), ledger_peak=cr['peak'] if cr else None, first_cut_len=cr['first_cut_len'] if cr else None)
        with open(fn, 'a') as f: f.write(json.dumps(row) + '\n')
    if time.time() - tlast > 60:
        tlast = time.time(); gen = sum(cur.values())
        print(f'[run127] {tlast - t0:.0f}s gen {gen} ({gen / (tlast - t0):.0f} tok/s) finished {done_n}/{len(jobs)} v127 {vllm127.STATS} ctl {ctl.S if ctl else None}', flush=True)
sec = time.time() - t0
rec = dict(arm=LBL, start_kv=a.start_kv, M=a.mb, finished=done_n, n=len(jobs), sec=sec, gen_tokens=sum(cur.values()), tok_s=sum(cur.values()) / sec, v127=vllm127.STATS, v121=vllm121.STATS,
           ctl=(ctl.S if ctl else None), gpu=torch.cuda.get_device_name(), ladder_len=(len(ctl.steps) if ctl else 0))
open(f'{a.out}/timing_{LBL}.jsonl', 'a').write(json.dumps(rec) + '\n')
print(f'[run127] done {LBL}: {done_n}/{len(jobs)} {sec:.0f}s {rec["tok_s"]:.0f} tok/s v127 {vllm127.STATS} ctl {ctl.S if ctl else None}', flush=True)
