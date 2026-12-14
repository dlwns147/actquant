"""E-0122 COPY of E-0120 gen120.py (exp label E-0122). E-0120: COPY of E-0111 run111b.py; only changes: MATH-train ids (mathtrain|...) use the MATH chat prompt (set pm), exp = E-0120.
E-0111 exec_2: run111 (exec_1) with item sources from files and per-layer PM-KVQ thresholds. One process = one arm x one item list.
  python run111b.py --arm A0|K3S5|K2|PK|LS|LSP --items <pool json>[,<pool json>] --out <dir> [--ids-file F] [--shard i/n] [--k 0,1] [--seed-base 64000]
                    [--pm reservation_pm.json] [--tag T] [--max-seqs 96]
Screen (Revision 2): --arm A0 --seed-base 111000 --k 0 (A0 = bf16 KV + fp32 state, no codec; an independent seed range: production uses
64000 + idx + k, k 0 / 1). Production: the five arms, --ids-file = the eligible list written by select111.py, seeds 64000 + idx + k.
--pm: PK / LSP read their per-layer thresholds (E111_PK T[l]) and LSP its switch length from reservation_pm.json[math][arm] (pm111.py);
without --pm they use exec_1's uniform reservation.json (labelled deviation rows).
Sampler, cap, prefill, engine settings, row fields: identical to run111 (T 1, top-p .95, top-k 20, cap 16,384, chunked prefill off).
Item sets: pool111_math.json -> set 'pm' (MATH); pool111_zebra.json -> set 'pz' (Zebra; template = tasks_tmpl.template on the item's messages)."""
import argparse, json, os, sys, time
os.environ.setdefault('VLLM_ENABLE_V1_MULTIPROCESSING', '0'); os.environ.setdefault('VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE', '0')
p = argparse.ArgumentParser()
p.add_argument('--arm', required=True, choices=['A0', 'K3S5', 'K2', 'PK', 'LS', 'LSP']); p.add_argument('--items', required=True); p.add_argument('--out', required=True)
p.add_argument('--ids-file', default=''); p.add_argument('--shard', default=''); p.add_argument('--k', default='0,1'); p.add_argument('--seed-base', type=int, default=64000)
p.add_argument('--cap', type=int, default=16384); p.add_argument('--tag', default=''); p.add_argument('--util', type=float, default=0.85); p.add_argument('--max-seqs', type=int, default=96)
p.add_argument('--res', default='/SSD/actquant_rloop/E-0111/code/reservation.json'); p.add_argument('--pm', default='')
p.add_argument('--model', default='/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16'); p.add_argument('--attn', default='TRITON_ATTN'); p.add_argument('--n', type=int, default=0)
a = p.parse_args()
RES = json.load(open(a.res))['math']
if a.arm == 'A0': arm_res = dict(); LSTAR = 0
elif a.pm and a.arm in ('PK', 'LSP'):
    arm_res = json.load(open(a.pm))['math']['arms'][a.arm]; LSTAR = arm_res.get('lstar') or 0
    os.environ['E111_PK'] = json.dumps(dict(bits=arm_res['bits'], T={str(l): arm_res['T'][str(l)] for l in range(8)}))
else:
    arm_res = RES['arms'][a.arm]; LSTAR = arm_res.get('lstar') or 0
    if a.arm in ('PK', 'LSP'): os.environ['E111_PK'] = json.dumps(dict(bits=arm_res['bits'], T={str(l): arm_res['thresholds'] for l in range(8)}))
os.environ['E111_LSTAR'] = str(LSTAR)
import vllm111
vllm111.install(a.arm)
import torch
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
os.makedirs(a.out, exist_ok=True)
jobs = []
for x in items:
    if x['id'].startswith(('math|', 'mathtrain|', 'dsr|')):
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
        row = dict(exp='E-0122', engine='v111-fake-' + a.arm, arm=a.arm + tagn, contest='math', R=RES['R'], set=s_, id=x['id'], idx=x['idx'], k=k, seed=sp.seed,
                   lstar=LSTAR, pk=json.loads(os.environ['E111_PK'])['T'] if 'E111_PK' in os.environ else None, pm=bool(a.pm), n_in=len(ids), n_tokens=len(g), n_gen=len(g),
                   cap=sp.max_tokens, hit_cap=not stop, finish=o.outputs[0].finish_reason, preempted=pre, switched=bool(LSTAR) and len(ids) + len(g) >= LSTAR,
                   t_done=round(time.time() - t0, 1), gen_ids=g, text=tok.decode(g[:-1] if stop else g, skip_special_tokens=False))
        if s_ == 'pm': row.update(bench='math', gold=x['gold'], level=x['level'], subject=x['subject'], prompt_len=len(ids))
        else: row.update(size=x['meta']['size'], doc=x['doc'])
        with open(fn, 'a') as f: f.write(json.dumps(row) + '\n')
    if time.time() - tlast > 60:
        tlast = time.time(); gen = sum(cur.values())
        print(f'[run111b] {tlast - t0:.0f}s gen {gen} ({gen / (tlast - t0):.0f} tok/s) finished {done_n}/{len(jobs)} stats {dict(vllm111.STATS)}', flush=True)
sec = time.time() - t0
rec = dict(arm=a.arm, tag=a.tag, shard=a.shard, finished=done_n, n=len(jobs), sec=sec, gen_tokens=sum(cur.values()), stats=dict(vllm111.STATS), gpu=torch.cuda.get_device_name())
open(f'{a.out}/timing_{a.arm}{tagn}_{a.shard.replace("/", "of") or "all"}.jsonl', 'a').write(json.dumps(rec) + '\n')
print(f'[run111b] done {a.arm}{tagn}: {done_n}/{len(jobs)} {sec:.0f}s stats {dict(vllm111.STATS)}', flush=True)
