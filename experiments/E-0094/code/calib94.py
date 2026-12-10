"""E-0094 step 1: fp16 greedy thinking traces of the 48 frozen MATH-train calibration items (results/calib_candidates.json, seed
94094) at a 16,384-token cap on engine93x mode 'fp' (no quantization), batch as large as fits. Per item: prompt ids, generated
ids, per-token fp32 log-prob of the chosen token (from the decode logits), top-1 margin, entropy, cap / stop.
  python calib94.py --out <dir> [--n 48] [--cap 16384]          (cwd = search_tf5, env E-0093 code/env.sh)"""
import argparse, json, os, sys, time
sys.path.insert(0, os.getcwd())
import torch
import engine85 as E85, engine93x as X
from transformers import AutoTokenizer
ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--n', type=int, default=48)
ap.add_argument('--cap', type=int, default=16384); ap.add_argument('--B', type=int, default=0); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
E94 = '/SSD/actquant_rloop/work/rloop/experiments/E-0094'; GiB = 2 ** 30; THINK_END = 151668
tok = AutoTokenizer.from_pretrained('/SSD/huggingface/Qwen/Qwen3-8B'); SUF = '\nPlease reason step by step, and put your final answer within \\boxed{}.'
C = json.load(open(f'{E94}/results/calib_candidates.json'))
its = [dict(idx=i, ids=tok(tok.apply_chat_template([{'role': 'user', 'content': c['problem'] + SUF}], tokenize=False, add_generation_prompt=True,
            enable_thinking=True), add_special_tokens=False).input_ids, cap=a.cap) for i, c in enumerate(C['items'][:a.n])]
for it, c in zip(its, C['items']): assert len(it['ids']) == c['prompt_tokens'], (it['idx'], len(it['ids']), c['prompt_tokens'])
ev, cfg = E85.build_ev(); model = ev.sample(E85.arch_of('fp16', cfg['linear'])); ev.awq_tm.master = None; ev.awq_tm = None; torch.cuda.empty_cache()
Tmax = max(len(x['ids']) for x in its) + a.cap + 16; row = 36 * 2 * 8 * ((Tmax + 511) // 512 * 512) * 128 * 2
free = torch.cuda.mem_get_info()[0]; B = a.B or max(1, min(len(its), int((free - 8 * GiB) // row)))
print(f'[calib] items {len(its)} Tmax {Tmax} row {row / GiB:.2f} GiB free {free / GiB:.1f} GiB -> B {B}', flush=True)
eng = X.Engine(model, mode='fp'); eng.alloc(B, Tmax); LP = {}
def hook(act, lg, prefill=False):
    lp = torch.log_softmax(lg.float(), -1).max(-1).values.tolist()
    for st, x in zip(act, lp): LP.setdefault(st['it']['idx'], []).append(x)
eng.on_step = hook; out = open(f'{a.out}/traces.jsonl', 'w'); t0 = time.time(); res = []
def done(it, r):
    c = C['items'][it['idx']]; g = r['gen_ids']; lp = LP.pop(it['idx']); assert len(lp) == len(g)
    d = dict(idx=it['idx'], level=c['level'], subject=c['subject'], prompt_ids=it['ids'], gen_ids=g, n_tokens=len(g), hit_cap=r['hit_cap'],
             closed_think=THINK_END in g, lp=lp, margins=r['margins'], ents=r['ents'], sec_decode=r['sec_decode'])
    out.write(json.dumps(d) + '\n'); out.flush(); res.append(d)
    print(f"[calib] item {it['idx']} n_tokens {len(g)} cap {r['hit_cap']} closed {d['closed_think']} t {time.time() - t0:.0f}s", flush=True)
eng.run(its, a.cap, True, 94094, done); out.close()
torch.cuda.synchronize(); el = time.time() - t0; ntok = sum(d['n_tokens'] for d in res)
summ = dict(n=len(res), B=B, Tmax=Tmax, wall_s=el, tokens=ntok, tok_per_s=ntok / el, peak_gib=torch.cuda.max_memory_allocated() / GiB,
            n_cap=sum(d['hit_cap'] for d in res), n_closed_think=sum(d['closed_think'] for d in res),
            n_tokens=sorted(d['n_tokens'] for d in res), prompt_gt_R=sum(len(x['ids']) > 128 for x in its))
json.dump(summ, open(f'{a.out}/summary.json', 'w'), indent=1); print('[calib] summary', json.dumps(summ), flush=True)
