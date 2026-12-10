"""E-0087 dense runner (from E-0085 run85.py): Qwen3-8B, one arm (fp16 | w4kv2), E-0085 engine, thinking, cap 32768, AIME then GPQA then MATH through one
continuous batch. Rows appended per item; finished items are skipped on a relaunch. cwd = search_tf5."""
import argparse, json, os, sys, time
sys.path.insert(0, os.getcwd())
import torch
import engine87 as G
from transformers import AutoTokenizer
p = argparse.ArgumentParser(); p.add_argument('--arm', required=True, choices=['fp16', 'w4kv2']); p.add_argument('--cap', type=int, default=32768); p.add_argument('--B', type=int, default=16)
p.add_argument('--smoke', action='store_true'); p.add_argument('--out', required=True); a = p.parse_args(); assert a.smoke or a.cap == 32768
os.makedirs(a.out, exist_ok=True); t0 = time.time(); arm = dict(fp16='fp', w4kv2='kv2')[a.arm]; fn = f'{a.out}/dense_{arm}.jsonl'
done = {json.loads(l)['id'] for l in open(fn)} if os.path.exists(fn) else set()
its = [x for x in json.load(open(os.environ['E87'] + f"/results/items/{'smoke' if a.smoke else 'items'}.json")) if x['id'] not in done]
if not its: raise SystemExit(0)
its.sort(key=lambda x: ['aime', 'gpqa', 'math'].index(x['bench']))
tok = AutoTokenizer.from_pretrained('/SSD/huggingface/Qwen/Qwen3-8B')
for x in its: x['ids'] = tok(tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids
ev, cfg = G.build_ev(); model = ev.sample(G.arch_of(a.arm, cfg['linear'])); ev.awq_tm.master = None; ev.awq_tm = None; torch.cuda.empty_cache()
eng = G.Engine(model, fp=arm == 'fp'); Tm = max(len(x['ids']) for x in its) + a.cap; free = torch.cuda.mem_get_info()[0]; row = 36 * 2 * 8 * 128 * 2 * (Tm + 16)
B = min(a.B, len(its), int((free - 5 * 2**30) // row)); print(f'[e87] dense {arm} ready {time.time() - t0:.0f}s free {free / 2**30:.1f} GiB row {row / 2**30:.2f} GiB B {B}', flush=True)
assert B >= 1; eng.alloc(B, Tm); ts = time.time()
def on_done(it, r):
    g = r['gen_ids']
    with open(fn, 'a') as f:
        f.write(json.dumps(dict(model='dense', arm=arm, bench=it['bench'], id=it['id'], gold=it['gold'], level=it['level'], subject=it['subject'], cap=a.cap, text=tok.decode(g, skip_special_tokens=False), t_end=time.time() - ts, **r)) + '\n')
eng.run(its, a.cap, greedy=False, seed=87000, on_done=on_done, log=lambda m: print(m, flush=True))
with open(f'{a.out}/dense_{arm}.timing.jsonl', 'a') as f: f.write(json.dumps(dict(model='dense', arm=arm, n=len(its), B=B, wall_s=time.time() - ts, peak_gib=torch.cuda.max_memory_allocated() / 2**30, setup_s=ts - t0)) + '\n')
