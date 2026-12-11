"""E-0094 exec_10: deployment-peak check. One pick per process.
  python -u dep94.py --arm T24a_knap --mode peak --out <json>           peak on Dep (B-row buffers) and, for reference, the padded engine (sw / pg), same process
  python -u dep94.py --arm T24a_knap --mode ident --out <json> [--cap 300]   2 MATH prompts: gen_ids of the padded engine vs Dep (B 2, and B 1 on item 0)
cwd = search_tf5; env = E-0093 env.sh, E-0094 code on PYTHONPATH. Synthetic tokens for peak (as tier94 / prog mem probe): prefill P = 832 on row 0, copied to the B rows,
8 decode steps with lens near the full reservation RES = 17,216 (arm 6: first the switch steps, as the exec_9 probe, then lens p + L - 20)."""
import argparse, gc, json, os, sys, time
sys.path.insert(0, os.getcwd())
import torch
ap = argparse.ArgumentParser(); ap.add_argument('--arm', required=True); ap.add_argument('--mode', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--B', type=int, default=0); ap.add_argument('--cap', type=int, default=300); ap.add_argument('--s', type=int, default=11776); ap.add_argument('--noref', action='store_true'); ap.add_argument('--cases', default='2:0,1;1:0')
a = ap.parse_args()
E94 = '/SSD/actquant_rloop/work/rloop/experiments/E-0094'; RES, P0 = 17216, 832; GiB = 2 ** 30
import engine85 as E85, engine93sp as SP, engine93sw as SW, engine93pg as PG, engine94dep as D, k93w4 as W, kvlayout as KL
pk = json.load(open(f'{E94}/results/picks/{a.arm}.json')); arch = pk['arch']; B = a.B or pk['B']; PROG = a.arm.endswith('_prog')
ev, cfg = E85.build_ev()
with W.capture() as cap: model = ev.sample(arch)
ev.awq_tm.master = None; ev.awq_tm = None; info = W.attach(model, cap.rec, keep_fake=False); del cap; gc.collect(); torch.cuda.empty_cache()
KV = SP.set_arch_kv(model, None); KLB = KL.kv_bytes_per_token(KV, 'sp3'); wb = SW.weight_bytes(model)
GR = os.environ.get('GRAPHS', '1') == '1'
mk = {'sw': lambda: SW.Engine(model, 'packed', GR), 'dep': lambda: D.Dep(model, 'packed', GR), 'pg': lambda: PG.Engine(model, a.s, P0, 16384, graphs=GR), 'deppg': lambda: D.DepPG(model, a.s, P0, 16384, graphs=GR)}
print(f'[dep94] {a.arm} B {B} ready; allocated {torch.cuda.memory_allocated() / GiB:.3f} GiB; weights {wb}; kv bytes/token {KLB}', flush=True)


def peak(kind, B):
    g = torch.Generator().manual_seed(94); eng = mk[kind](); gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize()
    base = torch.cuda.memory_allocated(); torch.cuda.reset_peak_memory_stats()
    if kind in ('sw', 'dep'): eng.alloc(B, RES)
    else: eng.alloc(B); eng.bench = True
    after = torch.cuda.memory_allocated(); kvb = eng.kv_packed_bytes()
    eng.prefill(torch.randint(1000, 150000, (P0,), generator=g).tolist(), 0)
    for r in range(1, B): eng.move(0, r, P0)
    if PROG:
        S = a.s
        for lens, nst in (([P0 + S - 12] * B, 8), ([P0 + S - 4] * B, 8)):
            for i in range(nst): eng.step(torch.randint(1000, 150000, (B,), generator=g).tolist(), lens); lens = [x + 1 for x in lens]
        lens = [P0 + 16384 - 20] * B
    else:
        lens = [RES - 24 - r for r in range(B)]
    for i in range(8): eng.step(torch.randint(1000, 150000, (B,), generator=g).tolist(), lens); lens = [x + 1 for x in lens]
    torch.cuda.synchronize(); free, tot = torch.cuda.mem_get_info()
    r = dict(kind=kind, B=B, base=base, after_alloc=after, peak_alloc=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved(),
             end_alloc=torch.cuda.memory_allocated(), proc_used_incl_ctx=tot - free, kv=kvb, tmax=getattr(eng, 'Tmax', None), phases=sorted(set(getattr(eng, 'phh', [0])[:B])))
    eng.free(); del eng; gc.collect(); torch.cuda.empty_cache()
    print('[dep94]', json.dumps({k: v for k, v in r.items()}), flush=True); return r


if a.mode == 'peak':
    kinds = ['deppg', 'pg'] if PROG else ['dep', 'sw']
    if a.noref: kinds = kinds[:1]
    res = dict(arm=a.arm, B=B, arch_kv_bytes_per_token=KLB, weights=wb, base_resident=torch.cuda.memory_allocated(), runs=[peak(k, B) for k in kinds],
               pick={k: v for k, v in pk.items() if k not in ('arch', 'ties')})
    json.dump(res, open(a.out, 'w'), indent=1)
else:
    from transformers import AutoTokenizer
    from datasets import load_dataset
    import numpy as np
    tok = AutoTokenizer.from_pretrained('/SSD/huggingface/Qwen/Qwen3-8B'); SUF = '\nPlease reason step by step, and put your final answer within \\boxed{}.'
    ds = load_dataset('HuggingFaceH4/MATH-500', split='test')
    its = [dict(id=i, idx=i, ids=tok(tok.apply_chat_template([{'role': 'user', 'content': ds[i]['problem'] + SUF}], tokenize=False, add_generation_prompt=True, enable_thinking=True),
                                         add_special_tokens=False).input_ids) for i in range(4)]
    pad, dep = ('pg', 'deppg') if PROG else ('sw', 'dep'); out = dict(arm=a.arm, cap=a.cap, cases=[], prompt_len=[len(x['ids']) for x in its]); print('[dep94-ident] prompt_len', out['prompt_len'], flush=True)
    for nb, sel in [(int(c.split(':')[0]), [int(x) for x in c.split(':')[1].split(',')]) for c in a.cases.split(';')]:
        gens = {}
        for kind in (pad, dep):
            eng = mk[kind](); Tm = max(len(its[i]['ids']) for i in sel) + a.cap
            if kind in ('sw', 'dep'): eng.alloc(nb, Tm)
            else: eng.alloc(nb, Tm)
            res = {}
            eng.run([its[i] for i in sel], a.cap, greedy=False, seed=89000, on_done=lambda it, r: res.__setitem__(it['idx'], r), log=lambda m: None)
            gens[kind] = {i: dict(gen=res[i]['gen_ids'], margins=res[i]['margins'], lps=res[i]['lps']) for i in sel}
            eng.free(); del eng; gc.collect(); torch.cuda.empty_cache()
        for i in sel:
            ga, gb = gens[pad][i]['gen'], gens[dep][i]['gen']
            out['cases'].append(dict(B=nb, item=i, n_pad=len(ga), n_dep=len(gb), tokens_identical=ga == gb, margins_identical=gens[pad][i]['margins'] == gens[dep][i]['margins'],
                                     lps_identical=gens[pad][i]['lps'] == gens[dep][i]['lps'], first_margin_diff=next((j for j, (x, y) in enumerate(zip(gens[pad][i]['margins'], gens[dep][i]['margins'])) if x != y), None), first_diff=next((j for j, (x, y) in enumerate(zip(ga, gb)) if x != y), None)))
            print('[dep94-ident]', json.dumps(out['cases'][-1]), flush=True)
    json.dump(out, open(a.out, 'w'), indent=1)
