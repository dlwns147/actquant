"""E-0085 runner: one arm, all endpoints: math (short in, long out, thinking, cap 16384), long_think (vt + json_kv 32K, thinking, cap 8192),
long_nothink (same items, E-0083's answer prefix, greedy, E-0083 caps 60 / 100). Sampler: Qwen3-8B generation_config for thinking,
greedy without. Rows appended per item to <out>/<arm>_<endpoint>.jsonl; finished items are skipped on a relaunch.
  python code/run85.py --arm w4kv4 --out <dir> [--smoke] [--endpoints ..]        (cwd = search_tf5)"""
import argparse, json, os, sys, time
sys.path.insert(0, os.getcwd())
import torch
import tasks85 as T, engine85 as G
from transformers import AutoTokenizer
ap = argparse.ArgumentParser(); ap.add_argument('--arm', required=True); ap.add_argument('--out', required=True); ap.add_argument('--smoke', action='store_true')
ap.add_argument('--endpoints', default='math,long_nothink,long_think'); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
t0 = time.time(); E = os.environ['E85']; SUF = '\nPlease reason step by step, and put your final answer within \\boxed{}.'
tok = AutoTokenizer.from_pretrained('/SSD/huggingface/Qwen/Qwen3-8B')
ev, cfg = G.build_ev(); arch = G.arch_of(a.arm, cfg['linear']); model = ev.sample(arch); ev.awq_tm.master = None; ev.awq_tm = None; torch.cuda.empty_cache()
sys.path.insert(0, 'tests/rloop'); import e0013_frame as FR
mem = FR.memory(FR.load_cfg(), arch) if a.arm != 'fp16' else None
eng = G.Engine(model, fp=a.arm == 'fp16')
print(f'[e85] {a.arm} ready {time.time() - t0:.0f}s memory_bytes {mem} weights+other {torch.cuda.memory_allocated() / 2**30:.1f} GiB', flush=True)
load = lambda n: json.load(open(f"{E}/results/items/{'smoke_' if a.smoke else ''}{n}.json"))
chat = lambda u, th: tok.apply_chat_template([{'role': 'user', 'content': u}], tokenize=False, add_generation_prompt=True, enable_thinking=th)
enc = lambda s: tok(s, add_special_tokens=False).input_ids
for ep in a.endpoints.split(','):
    if ep == 'math': its = [dict(x, ids=enc(chat(x['problem'] + SUF, True)), cap=16384) for x in load('math')]
    else:
        th = ep == 'long_think'; its = []
        for t in ('vt', 'json_kv'):
            for k, x in enumerate(load(t)):
                its.append(dict(x, idx=k + (1000 if t == 'vt' else 2000), ids=enc(chat(x['u'], th) + ('' if th else x['prefix'])), cap=8192 if th else T.CAPS[t],
                                gold_first=None if th else enc(' ' + x['gold'][0])[0]))
    fn = f'{a.out}/{a.arm}_{ep}.jsonl'; done = {json.loads(l)['id'] for l in open(fn)} if os.path.exists(fn) else set()
    groups = [[x for x in its if x['cap'] == c and x['id'] not in done] for c in sorted({x['cap'] for x in its})]
    for grp in groups:
        if not grp: continue
        cap = grp[0]['cap']; mx = max(len(x['ids']) for x in grp); B = min(24 if ep == 'math' else 10, len(grp)); eng.alloc(B, mx + cap)
        torch.cuda.reset_peak_memory_stats(); ts = time.time()
        def on_done(it, r):
            g = r['gen_ids']; body = g[:-1] if r['stop'] else g
            row = dict(arm=a.arm, endpoint=ep, task=it['task'], id=it['id'], gold=it['gold'], level=it.get('level'), subject=it.get('subject'), cap=cap,
                       text=tok.decode(body, skip_special_tokens=False), t_end=time.time() - ts, **r)
            with open(fn, 'a') as f: f.write(json.dumps(row) + '\n')
        eng.run(grp, cap, greedy=ep == 'long_nothink', seed=85000, on_done=on_done, log=lambda m: print(m, flush=True))
        with open(f'{a.out}/timing.jsonl', 'a') as f:
            f.write(json.dumps(dict(arm=a.arm, endpoint=ep, cap=cap, n=len(grp), B=B, sec=time.time() - ts, sec_per_item=(time.time() - ts) / len(grp), peak_gib=torch.cuda.max_memory_allocated() / 2**30, memory_bytes=mem)) + '\n')
        eng.free()
    print(f'[e85] {a.arm} {ep} finished {time.time() - t0:.0f}s', flush=True)
