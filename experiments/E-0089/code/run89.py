"""E-0089 runner (from E-0085 run85.py, math endpoint only): one arm, MATH thinking, Qwen3 sampler, cap 16384, per-item seeds
np.random.default_rng([89000, idx]) shared by every arm. Arch: fp16 / w<b>kv<b> uniform (gs 128, no pruning) or results/picks/<arm>.json
({"arch": ..}). Shard k/n takes items[k::n]. Rows appended per item to <out>/<arm>_math.jsonl; finished items are skipped on a relaunch.
  python $E89/code/run89.py --arm w4kv2 --out <dir> [--items math|smoke] [--shard 0/2] [--cap 16384] [--B 24]       (cwd = search_tf5)"""
import argparse, json, os, re, sys, time
sys.path.insert(0, os.getcwd())
import torch
import engine85 as G
from transformers import AutoTokenizer
ap = argparse.ArgumentParser(); ap.add_argument('--arm', required=True); ap.add_argument('--out', required=True); ap.add_argument('--items', default='math')
ap.add_argument('--shard', default='0/1'); ap.add_argument('--cap', type=int, default=16384); ap.add_argument('--B', type=int, default=24); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
t0 = time.time(); E = os.environ['E89']; SUF = '\nPlease reason step by step, and put your final answer within \\boxed{}.'; SEED = 89000


def arch_of(arm, linears, n=36):
    p = f'{E}/results/picks/{arm}.json'
    if os.path.exists(p): return json.load(open(p))['arch']
    if arm == 'fp16': w = kv = 16
    else: w, kv = map(int, re.fullmatch(r'w(\d)kv(\d)', arm).groups())
    return dict(q=dict(w={l: [w] * n for l in linears}, k=[[kv, 128]] * n, v=[[kv, 128]] * n), p=dict(k=[0] * n, v=[0] * n))


tok = AutoTokenizer.from_pretrained('/SSD/huggingface/Qwen/Qwen3-8B')
ev, cfg = G.build_ev(); arch = arch_of(a.arm, cfg['linear']); model = ev.sample(arch); ev.awq_tm.master = None; ev.awq_tm = None; torch.cuda.empty_cache()
sys.path.insert(0, 'tests/rloop'); import e0013_frame as FR
mem = FR.memory(FR.load_cfg(), arch) if a.arm != 'fp16' else None
eng = G.Engine(model, fp=a.arm == 'fp16')
print(f'[e89] {a.arm} ready {time.time() - t0:.0f}s memory_bytes {mem} weights+other {torch.cuda.memory_allocated() / 2**30:.1f} GiB', flush=True)
chat = lambda u: tok.apply_chat_template([{'role': 'user', 'content': u}], tokenize=False, add_generation_prompt=True, enable_thinking=True)
enc = lambda s: tok(s, add_special_tokens=False).input_ids
k, n = map(int, a.shard.split('/'))
its = [dict(x, ids=enc(chat(x['problem'] + SUF))) for x in json.load(open(f'{E}/results/items/{a.items}.json'))][k::n]
fn = f'{a.out}/{a.arm}_math.jsonl'; done = {json.loads(l)['id'] for l in open(fn)} if os.path.exists(fn) else set()
grp = [x for x in its if x['id'] not in done]; cap = a.cap
if grp:
    B = min(a.B, len(grp)); eng.alloc(B, max(len(x['ids']) for x in grp) + cap); torch.cuda.reset_peak_memory_stats(); ts = time.time()
    def on_done(it, r):
        g = r['gen_ids']; body = g[:-1] if r['stop'] else g
        row = dict(arm=a.arm, endpoint='math', task='math', id=it['id'], gold=it['gold'], level=it.get('level'), subject=it.get('subject'), cap=cap, shard=a.shard,
                   text=tok.decode(body, skip_special_tokens=False), t_end=time.time() - ts, **r)
        with open(fn, 'a') as f: f.write(json.dumps(row) + '\n')
    eng.run(grp, cap, greedy=False, seed=SEED, on_done=on_done, log=lambda m: print(m, flush=True))
    with open(f'{a.out}/timing.jsonl', 'a') as f:
        f.write(json.dumps(dict(arm=a.arm, endpoint='math', shard=a.shard, cap=cap, n=len(grp), B=B, sec=time.time() - ts, sec_per_item=(time.time() - ts) / len(grp),
                                peak_gib=torch.cuda.max_memory_allocated() / 2**30, memory_bytes=mem)) + '\n')
    eng.free()
print(f'[e89] {a.arm} shard {a.shard} finished {len(grp)} items {time.time() - t0:.0f}s', flush=True)
