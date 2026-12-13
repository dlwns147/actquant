"""E-0111 exec_1: the five contest arms on the vLLM fake-quant runner (vllm111 = E-0110 vllm110 + PK / LSP), one process = one arm x one contest.
  python run111.py --arm K3S5|K2|PK|LS|LSP --contest math|ruler_8k|ruler_16k|ruler_32k --out <dir> [--sets math,zebra] [--k 0,1]
                   [--bins lt8,8-16] [--n N] [--ids a,b] [--max-sec S] [--lstar N] [--res reservation.json]
Arms: 1 K3S5 (KV3 g128 + GGA+PW), 2 K2 (KV2 + fp32 state), 3 PK (fp32 state + progressive KV 16 -> 8 -> 4 -> 2 at the reservation's thresholds),
4 LS (KV3 + fp32 state until L*, then GGA+PW), 5 LSP (PK's cache under the combined schedule + the state switch at its L*). L* / thresholds are read
from results/reservation.json[contest] (fixed before scoring); --lstar overrides L* (unit tests: 0 = K3S5, 99999999 = never switch).
MATH: short200 (E-0100) + e90 (E-0090) items whose A0 output (E-0098 exec_17 A0 rows, cap 16,384) is in --bins (lt8: < 8,192; 8-16: 8,192-16,383);
ZebraLogic (E-0106 items; A0 = E-0108 zebra_prod) in the same bins. Sampler as exec_17 / E-0110 (T 1, top-p .95, top-k 20), seed 64000 + idx + k
(prereg: SEED_BASE + idx + k), k in --k; cap 16,384; whole prompt prefilled in one step (chunked prefill off in every arm).
RULER (contest ruler_<len>): E-0106 RULER-hard cells ru_mk3 / ru_vt / ru_cwe / ru_qa2 at that length (50 items each), greedy, item cap, as run108.
Rows: MATH / Zebra <out>/<arm>_<set>.jsonl; RULER <out>/<cell>/<arm>.jsonl (resumable by (id, k))."""
import argparse, json, os, sys, time
os.environ.setdefault('VLLM_ENABLE_V1_MULTIPROCESSING', '0'); os.environ.setdefault('VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE', '0')
p = argparse.ArgumentParser()
p.add_argument('--arm', required=True, choices=['K3S5', 'K2', 'PK', 'LS', 'LSP', 'K', 'K2S5']); p.add_argument('--contest', default='math'); p.add_argument('--out', required=True)
p.add_argument('--sets', default='math,zebra'); p.add_argument('--k', default='0,1'); p.add_argument('--bins', default='lt8,8-16')
p.add_argument('--cap', type=int, default=16384); p.add_argument('--n', type=int, default=0); p.add_argument('--ids', default=''); p.add_argument('--tag', default='')
p.add_argument('--max-sec', type=float, default=0); p.add_argument('--short-first', action='store_true'); p.add_argument('--util', type=float, default=0.85); p.add_argument('--max-seqs', type=int, default=128)
p.add_argument('--lstar', type=int, default=-1); p.add_argument('--pkT', default=''); p.add_argument('--res', default='/SSD/actquant_rloop/E-0111/code/reservation.json')
p.add_argument('--model', default='/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16'); p.add_argument('--attn', default='TRITON_ATTN')
a = p.parse_args()
RES = json.load(open(a.res))[a.contest]
arm_res = RES['arms'].get(a.arm, dict(bits=[8, 4, 2], thresholds=[0, 0, 0]))       # K / K2S5: unit-test references only
LSTAR = a.lstar if a.lstar >= 0 else arm_res.get('lstar') or 0
os.environ['E111_LSTAR'] = str(LSTAR)
if a.arm in ('PK', 'LSP'):
    TH = [int(t) for t in a.pkT.split(',')] if a.pkT else arm_res['thresholds']      # --pkT: unit tests (0,0,0 = KV2 from the start; huge = bf16)
    arm_res = dict(arm_res, thresholds=TH)
    os.environ['E111_PK'] = json.dumps(dict(bits=arm_res['bits'], T={str(l): TH for l in range(8)}))
import vllm111
vllm111.install(a.arm)
import torch
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt
from transformers import AutoTokenizer
from tasks_tmpl import template
X = '/SSD/actquant_rloop'
tok = AutoTokenizer.from_pretrained(a.model)
IM_END = tok.convert_tokens_to_ids('<|im_end|>')
KS = [int(k) for k in a.k.split(',')]
def inbin(n):
    b = 'lt8' if n < 8192 else ('8-16' if n < 16384 else 'cap')
    return b in a.bins.split(','), b
jobs = []                         # (set, file, item, ids, a0, bin, k, sampling)
os.makedirs(a.out, exist_ok=True); tagn = f'_{a.tag}' if a.tag else ''
if a.contest == 'math':
    SP = lambda x, k: SamplingParams(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, max_tokens=a.cap, seed=64000 + int(x['idx']) + k, stop_token_ids=[IM_END],
                                     skip_special_tokens=False, detokenize=False)
    SETS = {'short200': f'{X}/E-0100/short200.json', 'e90': f'{X}/work/rloop/experiments/E-0090/results/items/items.json'}
    if 'math' in a.sets.split(','):
        for s, fi in SETS.items():
            a0 = {json.loads(l)['id']: json.loads(l)['n_tokens'] for l in open(f'{X}/E-0098/x17/prod/A0_{s}.jsonl')}
            for x in json.load(open(fi)):
                ok, b = inbin(a0.get(x['id'], 99999))
                if not ok: continue
                ids = tok(tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids
                assert len(ids) < 2048
                for k in KS: jobs.append((s, f'{a.out}/{a.arm}{tagn}_{s}.jsonl', x, ids, a0[x['id']], b, k, SP(x, k)))
    if 'zebra' in a.sets.split(','):
        a0 = {json.loads(l)['id']: json.loads(l)['n_gen'] for l in open(f'{X}/E-0108/zebra_prod/zebra/A0.jsonl')}
        for x in json.load(open(f'{X}/work/rloop/experiments/E-0106/results/raw/items/zebra.json')):
            ok, b = inbin(a0.get(x['id'], 99999))
            if not ok: continue
            ids = tok(template(tok, x), add_special_tokens=False).input_ids; assert len(ids) < 2048
            for k in KS: jobs.append(('zebra', f'{a.out}/{a.arm}{tagn}_zebra.jsonl', x, ids, a0[x['id']], b, k, SP(x, k)))
else:
    L = a.contest.split('_')[1]
    for t in ('ru_mk3', 'ru_vt', 'ru_cwe', 'ru_qa2'):
        c = f'{t}@{L}'; fi = f'{X}/work/rloop/experiments/E-0106/results/raw/items/{c}.json'
        for x in json.load(open(fi)):
            assert not x['think']
            ids = tok(x['prompt'] if 'prompt' in x else template(tok, x), add_special_tokens=False).input_ids
            jobs.append((c, f'{a.out}/{c}/{a.arm}{tagn}.jsonl', x, ids, None, L, 0,
                         SamplingParams(temperature=0.0, max_tokens=x['cap'], stop_token_ids=[IM_END], skip_special_tokens=False, detokenize=False)))
if a.ids: keep = set(a.ids.split(',')); jobs = [j for j in jobs if j[2]['id'] in keep]
jobs.sort(key=lambda j: (j[4] or len(j[3])) * (1 if a.short_first else -1))           # longest first (they cannot finish late); --short-first: smoke
if a.n: jobs = jobs[:a.n]
done = {}
for fn in {j[1] for j in jobs}:
    if os.path.exists(fn): done[fn] = {(json.loads(l)['id'], json.loads(l).get('k', 0)) for l in open(fn)}
jobs = [j for j in jobs if (j[2]['id'], j[6]) not in done.get(j[1], set())]
if not jobs: print('[run111] nothing to do', flush=True); sys.exit(0)
MML = (max(len(j[3]) + j[7].max_tokens for j in jobs) + 16 + 1023) // 1024 * 1024
print(f'[run111] arm {a.arm} contest {a.contest} R {RES["R"]} LSTAR {LSTAR} PK {os.environ.get("E111_PK")} jobs {len(jobs)} max_model_len {MML} max_seqs {a.max_seqs}', flush=True)
llm = LLM(model=a.model, dtype='bfloat16', max_model_len=MML, gpu_memory_utilization=a.util, max_num_seqs=a.max_seqs, max_num_batched_tokens=MML,
          enable_prefix_caching=False, enable_chunked_prefill=False, mamba_ssm_cache_dtype='float32', seed=0,
          limit_mm_per_prompt={'image': 0, 'video': 0}, attention_backend=a.attn, compilation_config={'cudagraph_mode': 'PIECEWISE'})
eng = llm.llm_engine; byid = {}
for n, j in enumerate(jobs):
    eng.add_request(f'e111r{n}', TokensPrompt(prompt_token_ids=j[3]), j[7]); byid[f'e111r{n}'] = j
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
        rk = key(o.request_id); s_, fn, x, ids, a0n, b, k, sp = byid[rk]; done_n += 1
        g = list(o.outputs[0].token_ids); stop = bool(g) and g[-1] in (IM_END, tok.eos_token_id)
        pre = sum(1 for r in vllm111.PREEMPTED if r == o.request_id or r.startswith(rk + '-'))
        row = dict(exp='E-0111', engine='v111-fake-' + a.arm, arm=a.arm + tagn, contest=a.contest, R=RES['R'], set=s_, id=x['id'], idx=x.get('idx'), k=k, bin=b,
                   lstar=LSTAR, pk=arm_res.get('thresholds'), n_in=len(ids), n_tokens=len(g), n_gen=len(g), cap=sp.max_tokens, hit_cap=not stop,
                   finish=o.outputs[0].finish_reason, preempted=pre, a0_n=a0n, switched=bool(LSTAR) and len(ids) + len(g) >= LSTAR,
                   t_done=round(time.time() - t0, 1), gen_ids=g, text=tok.decode(g[:-1] if stop else g, skip_special_tokens=False))
        if s_ in ('short200', 'e90'): row.update(bench='math', gold=x['gold'], level=x['level'], subject=x['subject'], prompt_len=len(ids))
        elif s_ == 'zebra': row.update(size=x['meta']['size'], doc=x['doc'])
        else: row.update(cell=s_, task=s_.split('@')[0], L=int(s_.split('@')[1][:-1]) * 1024, doc=x['doc'], n_in_e106=x.get('n_in'))
        os.makedirs(os.path.dirname(fn), exist_ok=True)
        with open(fn, 'a') as f: f.write(json.dumps(row) + '\n')
    if a.max_sec and time.time() - t0 > a.max_sec:
        print(f'[run111] window {a.max_sec:.0f}s reached: finished {done_n}/{len(jobs)}', flush=True); break
    if time.time() - tlast > 60:
        tlast = time.time(); gen = sum(cur.values())
        print(f'[run111] {tlast - t0:.0f}s gen {gen} ({gen / (tlast - t0):.0f} tok/s) finished {done_n}/{len(jobs)} stats {dict(vllm111.STATS)}', flush=True)
sec = time.time() - t0
rec = dict(arm=a.arm, contest=a.contest, lstar=LSTAR, finished=done_n, n=len(jobs), sec=sec, gen_tokens=sum(cur.values()), stats=dict(vllm111.STATS),
           kvcnt=[int(v) for v in vllm111._CNT[next(iter(vllm111._CNT))][0].tolist()] if vllm111._CNT else None, gpu=torch.cuda.get_device_name(), host=os.uname().nodename)
open(f'{a.out}/timing_{a.arm}{tagn}_{a.contest}.jsonl', 'a').write(json.dumps(rec) + '\n')
print(f'[run111] done {a.arm}{tagn} {a.contest}: {done_n}/{len(jobs)} {sec:.0f}s stats {dict(vllm111.STATS)} kvcnt {rec["kvcnt"]}', flush=True)
