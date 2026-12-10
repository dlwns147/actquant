"""E-0091 rev 6 dense runner = run5d.py ported to engine93 (E-0093: packed KIVI 2/4 + Hadamard K and V, batch-invariant, own-length rows; W4 = project AWQ table).
One arm,
greedy, non-thinking (prompt text carries the chat template). Arms: fp16 (BF16 + KV16), w4kv4, w4kv2, knap5.155, grid5.155 (engine85.arch_of).
--sel smoke | timing | rest: smoke = r5_smoke items; timing = order 0-7 of each cell; rest = order 8 .. 8+n-1, n per cell from results/plan6.json.
engine93 allocates zeroed buffers itself. Mode: fp16 -> 'fp', w4kv4 / w4kv2 -> 'packed', knap5.155 / grid5.155 -> engine93x (needs E-0093 results/s6 PASS; guard below).
Cells run A then B; cap per item from the item file (identical across arms); --cap_override only for the smoke.
Rows -> <out>/dense/<arm>.jsonl (resumable: finished ids skipped); per cell timing -> <out>/dense/timing.jsonl.
  python -u $E91/code/run5d.py --arm w4kv2 --out <dir> --sel timing [--B 24] [--mem_gib 88]      (cwd = search_tf5)"""
import argparse, json, os, sys, time
sys.path.insert(0, os.getcwd())
import torch
ap = argparse.ArgumentParser(); ap.add_argument('--arm', required=True); ap.add_argument('--out', required=True); ap.add_argument('--sel', required=True, choices=['smoke', 'timing', 'rest'])
ap.add_argument('--B', type=int, default=32); ap.add_argument('--mem_gib', type=float, default=88.0); ap.add_argument('--cap_override', type=int, default=0); a = ap.parse_args()
torch.cuda.set_per_process_memory_fraction(min(1.0, a.mem_gib * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory))
E91 = '/SSD/actquant_rloop/work/rloop/experiments/E-0091'; I = '/SSD/actquant_rloop/E-0091/items'
t0 = time.time(); BITS = dict(fp16=16, w4kv4=4, w4kv2=2).get(a.arm, 4)
KVB = 36 * 2 * 8 * 128 * (2 if a.arm == 'fp16' else BITS / 8 + 0.25)   # bytes of K+V per token: BF16 (fp) or codes + BF16 scale / min (packed; conservative) + 2x margin below
if a.sel == 'smoke': its = json.load(open(f'{I}/r5_smoke_dense.json'))
else:
    its = json.load(open(f'{I}/r5_dense.json'))
    if a.sel == 'timing': its = [x for x in its if x['order'] < 8]
    else:
        n = json.load(open(f'{E91}/results/plan6.json'))['n_rest']['dense']; its = [x for x in its if 8 <= x['order'] < 8 + n[x['cell']]]
if a.cap_override: [x.update(cap=a.cap_override) for x in its]
os.makedirs(f'{a.out}/dense', exist_ok=True); fn = f'{a.out}/dense/{a.arm}.jsonl'
done = {json.loads(l)['id'] for l in open(fn)} if os.path.exists(fn) else set(); its = [x for x in its if x['id'] not in done]
if not its: print('[e91] nothing to do', fn); raise SystemExit(0)
from transformers import AutoTokenizer
if a.arm in ('knap5.155', 'grid5.155'):
    import subprocess
    g = subprocess.run([sys.executable, '-I', f'{E91}/code/guard_s6.py'], capture_output=True, text=True)
    print('[e91] guard_s6:', g.stdout.strip(), flush=True)
    if g.returncode: raise SystemExit(4)
    import engine93x as G
else:
    import engine93 as G
    if a.arm != 'fp16': import engine93s as S   # packed uniform arms: engine93s (E-0093 step 9); fp16 stays on engine93 'fp' (engine93s is packed-only)
tok = AutoTokenizer.from_pretrained('/SSD/huggingface/Qwen/Qwen3-8B'); enc = lambda s: tok(s, add_special_tokens=False).input_ids
ev, cfg = G.build_ev(); arch = G.arch_of(a.arm, cfg['linear']); model = ev.sample(arch); ev.awq_tm.master = None; ev.awq_tm = None; torch.cuda.empty_cache()
sys.path.insert(0, 'tests/rloop'); import e0013_frame as FR
mem = FR.memory(FR.load_cfg(), arch) if a.arm != 'fp16' else None
MODE = 'fp' if a.arm == 'fp16' else ('fake' if a.arm in ('knap5.155', 'grid5.155') else 'packed')   # the two picks use ThinK pruning + group 32 / 64 (engine93x packed asserts none): fake mode (batch-invariant, same rule as engine85); PI to confirm, see report
eng = S.Engine(model) if (MODE == 'packed') else G.Engine(model, mode=MODE); ENG = 'e93s' if MODE == 'packed' else 'e93'; wgib = torch.cuda.memory_allocated() / 2 ** 30; t_load = time.time() - t0
print(f'[e91] dense {a.arm} {a.sel} ready {t_load:.0f}s memory_bytes {mem} weights+other {wgib:.1f} GiB items {len(its)}', flush=True)
for x in its: x['ids'] = enc(x['prompt'])
for cell in ('A', 'B'):
    grp = sorted([x for x in its if x['cell'] == cell], key=lambda x: x['order'])
    if not grp: continue
    cap = grp[0]['cap']; mx = max(len(x['ids']) for x in grp)
    B = max(1, min(a.B, len(grp), int((a.mem_gib - wgib - 10) * 2 ** 30 // ((mx + cap) * KVB * 1.3)))); eng.alloc(B, mx + cap)
    torch.cuda.reset_peak_memory_stats(); ts = time.time()
    def on_done(it, r):
        g = r['gen_ids']; body = g[:-1] if r['stop'] else g
        row = dict(model='dense', engine=ENG, arm=a.arm, task=it['task'], cell=it['cell'], L=it['cell'], tier=it['tier'], phase=it['phase'], order=it['order'], id=it['id'], idx=it['idx'],
                   cap=cap, text=tok.decode(body, skip_special_tokens=True), t_end=time.time() - ts, B=B, **r)
        with open(fn, 'a') as f: f.write(json.dumps(row) + '\n')
    eng.run(grp, cap, greedy=True, seed=91091, on_done=on_done, log=lambda m: print(m, flush=True))
    with open(f'{a.out}/dense/timing.jsonl', 'a') as f:
        f.write(json.dumps(dict(model='dense', engine=ENG, arm=a.arm, sel=a.sel, cell=cell, cap=cap, n=len(grp), B=B, sec=time.time() - ts, load_sec=t_load,
                                peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30, memory_bytes=mem, end=time.time())) + '\n')
    eng.free(); print(f'[e91] dense {a.arm} {a.sel} cell {cell} n={len(grp)} B={B} {time.time() - ts:.0f}s', flush=True)
print(f'[e91] dense {a.arm} {a.sel} finished {time.time() - t0:.0f}s', flush=True)
