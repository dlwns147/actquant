"""E-0091 dense runner (Qwen3-8B, E-0085 engine85 unchanged: project AWQ table + KIVI fake-quant KV, continuous batching), one arm,
greedy, non-thinking (the prompt text already carries the chat template). Arms: fp16 (BF16 + KV16), w4kv4, w4kv2, knap5.155, grid5.155
(engine85.arch_of). Rows appended per item to <out>/dense/<arm>.jsonl (resumable: finished ids skipped).
  python -u $E91/code/run91.py --arm w4kv2 --out <dir> [--smoke] [--tasks vt,mk3,...] [--mem_gib 60]      (cwd = search_tf5)"""
import argparse, json, os, sys, time
sys.path.insert(0, os.getcwd())
import torch
ap = argparse.ArgumentParser(); ap.add_argument('--arm', required=True); ap.add_argument('--out', required=True); ap.add_argument('--smoke', action='store_true')
ap.add_argument('--tasks', default='vt,mk3,qa1,qa2,qa3,html_0.5k,html_2k'); ap.add_argument('--mem_gib', type=float, default=60.0); a = ap.parse_args()
torch.cuda.set_per_process_memory_fraction(min(1.0, a.mem_gib * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory))
import engine85 as G
from transformers import AutoTokenizer
t0 = time.time(); KVB = 36 * 2 * 8 * 128 * 2                     # BF16 K+V bytes per token (engine85 stores KV in BF16 for every arm)
its = json.load(open(f"/SSD/actquant_rloop/E-0091/items/{'smoke_' if a.smoke else ''}dense.json"))
tasks = a.tasks.split(','); its = [x for x in its if x['task'] in tasks]
os.makedirs(f'{a.out}/dense', exist_ok=True); fn = f'{a.out}/dense/{a.arm}.jsonl'
done = {json.loads(l)['id'] for l in open(fn)} if os.path.exists(fn) else set(); its = [x for x in its if x['id'] not in done]
if not its: print('[e91] nothing to do', fn); raise SystemExit(0)
tok = AutoTokenizer.from_pretrained('/SSD/huggingface/Qwen/Qwen3-8B'); enc = lambda s: tok(s, add_special_tokens=False).input_ids
ev, cfg = G.build_ev(); arch = G.arch_of(a.arm, cfg['linear']); model = ev.sample(arch); ev.awq_tm.master = None; ev.awq_tm = None; torch.cuda.empty_cache()
sys.path.insert(0, 'tests/rloop'); import e0013_frame as FR
mem = FR.memory(FR.load_cfg(), arch) if a.arm != 'fp16' else None
eng = G.Engine(model, fp=a.arm == 'fp16'); wgib = torch.cuda.memory_allocated() / 2 ** 30
print(f'[e91] dense {a.arm} ready {time.time() - t0:.0f}s memory_bytes {mem} weights+other {wgib:.1f} GiB items {len(its)}', flush=True)
for x in its:
    x['ids'] = enc(x['prompt']); x['gold_first'] = enc(' ' + x['gold'][0])[0] if x['task'] in ('vt', 'mk3') else None
order = []
for x in its:
    k = (x['task'], x['L'])
    if k not in order: order.append(k)
for k in order:
    grp = [x for x in its if (x['task'], x['L']) == k]; cap = grp[0]['cap']; mx = max(len(x['ids']) for x in grp)
    B = max(1, min(12, len(grp), int((a.mem_gib - wgib - 8) * 2 ** 30 // ((mx + cap) * KVB)))); eng.alloc(B, mx + cap)
    torch.cuda.reset_peak_memory_stats(); ts = time.time()
    def on_done(it, r):
        g = r['gen_ids']; body = g[:-1] if r['stop'] else g
        row = dict(model='dense', arm=a.arm, task=it['task'], L=it['L'], tier=it['tier'], id=it['id'], idx=it['idx'], gold=it['gold'], question=it.get('question'),
                   cap=cap, text=tok.decode(body, skip_special_tokens=True), t_end=time.time() - ts, **r)
        with open(fn, 'a') as f: f.write(json.dumps(row) + '\n')
    eng.run(grp, cap, greedy=True, seed=91091, on_done=on_done, log=lambda m: print(m, flush=True))
    with open(f'{a.out}/dense/timing.jsonl', 'a') as f:
        f.write(json.dumps(dict(arm=a.arm, task=k[0], L=k[1], cap=cap, n=len(grp), B=B, sec=time.time() - ts, peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30, memory_bytes=mem)) + '\n')
    eng.free(); print(f'[e91] dense {a.arm} {k} n={len(grp)} B={B} {time.time() - ts:.0f}s', flush=True)
print(f'[e91] dense {a.arm} finished {time.time() - t0:.0f}s', flush=True)
