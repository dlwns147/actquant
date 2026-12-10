"""E-0094 p1 GPU part (items 4-5). cwd = search_tf5, env = E-0093 code/env.sh + E-0094 code on PYTHONPATH. One GPU.
 A. peak: CUDA high-water (max_memory_allocated / reserved) through prefill (P tokens) + decode at lens ~ full reservation, engine93x packed, B in {1, 24},
    cfgs cheapest (K2V2), w4kv2, w4kv4, mixA. The model's weights are the engine's dense fake-quant bf16 copy (identical for every W width); the deployed
    weight bytes come from the formula, so overhead(B) = peak - weights_resident - formula KV(B).
 B. decode step time and aggregate tok/s at B in {1, 24}, contexts 1024 / 8192 / 16384 (w4kv2 packed).
 C. teacher-forced forward over one 6K and one 16K trace, K/V fake-quant cache path, per-token NLL (chunked): s per trace; plus the time to switch one W component
    (ev.sample of an arch that differs in one layer) and one K / V component (set_kv_bits).
 D. generation: 8 MATH-train candidate items, cap 16384, greedy, B = 24 rows (8 active), walltime limit --gen_min; tokens, steps, s/item."""
import argparse, json, os, sys, time
sys.path.insert(0, os.getcwd())
import torch
import engine85 as E85, engine93x as X
from accept93x_cfgs import CFGS
from transformers import AutoTokenizer
ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--gen_min', type=float, default=25); ap.add_argument('--stages', default='ABCD'); a = ap.parse_args()
E94 = '/SSD/actquant_rloop/work/rloop/experiments/E-0094'; RES = 17216; P = 832; res = {}
def save(): json.dump(res, open(a.out, 'w'), indent=1)
ev, cfg = E85.build_ev(); model = ev.sample(E85.arch_of('w4kv4', cfg['linear'])); ev.awq_tm.master = None; torch.cuda.empty_cache()
wres = torch.cuda.memory_allocated(); res['weights_resident_bytes'] = wres; print('[p1] weights resident GiB', wres / 2**30, flush=True)
g = torch.Generator().manual_seed(94); CF = dict(CFGS, cheapest=([2] * 36, [2] * 36)); GiB = 2 ** 30
if 'A' in a.stages:
    res['peak'] = []
    for cf in ('cheapest', 'w4kv2', 'w4kv4', 'mixA'):
        X.set_kv_bits(model, *CF[cf]); eng = X.Engine(model, mode='packed')
        for B in (1, 24):
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); base = torch.cuda.memory_allocated()
            eng.alloc(B, RES); eng.prefill(torch.randint(1000, 150000, (P,), generator=g).tolist(), 0)
            for r in range(1, B): eng.move(0, r, P)
            lens = [RES - 24 - r for r in range(B)]
            for i in range(8): eng.step(torch.randint(1000, 150000, (B,), generator=g).tolist(), lens); lens = [x + 1 for x in lens]
            torch.cuda.synchronize(); r = dict(cfg=cf, B=B, peak_alloc=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved(), base=base,
                                                 after_alloc_only=None)
            eng.free(); res['peak'].append(r); print('[p1] peak', json.dumps(r), flush=True); save()
if 'B' in a.stages:
    res['step'] = []; X.set_kv_bits(model, *CF['w4kv2']); eng = X.Engine(model, mode='packed')
    for B in (1, 24):
        eng.alloc(B, RES)
        for C in (1024, 8192, 16384):
            eng.prefill(torch.randint(1000, 150000, (C,), generator=g).tolist(), 0)
            for r in range(1, B): eng.move(0, r, C)
            lens = [C - 7 * r - 40 for r in range(B)]; nd = 24 if B == 1 else 24
            for i in range(6): eng.step(torch.randint(1000, 150000, (B,), generator=g).tolist(), lens); lens = [x + 1 for x in lens]
            torch.cuda.synchronize(); t0 = time.time()
            for i in range(nd): eng.step(torch.randint(1000, 150000, (B,), generator=g).tolist(), lens); lens = [x + 1 for x in lens]
            torch.cuda.synchronize(); dt = (time.time() - t0) / nd; r = dict(B=B, ctx=C, sec_per_step=dt, tok_per_s=B / dt); res['step'].append(r); print('[p1] step', json.dumps(r), flush=True); save()
        eng.free()
if 'C' in a.stages:
    res['tf'] = {}; X.set_kv_bits(model, *CF['w4kv2'])
    import model.tf5.convert as CV
    def tf(n):
        ids = torch.randint(1000, 150000, (1, n), generator=g).cuda(); torch.cuda.synchronize(); t0 = time.time()
        c = CV.make_kivi_cache(model.config)
        with torch.no_grad():
            lg = model(ids, cache=c, use_cache=True, logits_to_keep=0).logits[0]; tg = torch.cat([ids[0, 1:], ids[0, :1]])
            nll = torch.cat([-torch.log_softmax(lg[i:i + 2048].float(), -1).gather(1, tg[i:i + 2048, None]).squeeze(1) for i in range(0, n, 2048)])
        torch.cuda.synchronize(); return time.time() - t0, torch.cuda.max_memory_allocated() / GiB
    torch.cuda.reset_peak_memory_stats(); tf(512)
    for n in (6144, 16384):
        try: torch.cuda.reset_peak_memory_stats(); s, pk = tf(n); res['tf'][n] = dict(sec=s, peak_gib=pk)
        except torch.OutOfMemoryError: res['tf'][n] = dict(error='OOM')
        print('[p1] tf', n, res['tf'][n], flush=True); save()
    t0 = time.time(); X.set_kv_bits(model, [4] * 35 + [2], [4] * 36); res['tf']['kv_component_switch_s'] = time.time() - t0
    A = E85.arch_of('w4kv4', cfg['linear']); A['q']['w'][cfg['linear'][0]][5] = 2
    t0 = time.time(); ev.sample(A); torch.cuda.synchronize(); res['tf']['w_component_switch_s'] = time.time() - t0; print('[p1] switch', res['tf'], flush=True); save()
    ev.sample(E85.arch_of('w4kv4', cfg['linear'])); X.set_kv_bits(model, *CF['w4kv2'])
if 'D' in a.stages:
    tok = AutoTokenizer.from_pretrained('/SSD/huggingface/Qwen/Qwen3-8B'); SUF = '\nPlease reason step by step, and put your final answer within \\boxed{}.'
    cal = json.load(open(f'{E94}/results/calib_candidates.json'))['items'][:8]
    its = [dict(idx=i, ids=tok(tok.apply_chat_template([{'role': 'user', 'content': c['problem'] + SUF}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids, cap=16384) for i, c in enumerate(cal)]
    X.set_kv_bits(model, *CF['w4kv2']); eng = X.Engine(model, mode='packed'); eng.alloc(24, RES); done = []; T0 = time.time(); last = {}
    class Stop(Exception): pass
    def hook(act, lg, prefill=False):
        last['act'] = [(st['it']['idx'], len(st['gen'])) for st in act]
        if time.time() - T0 > a.gen_min * 60: raise Stop()
    eng.on_step = hook
    try: eng.run(its, 16384, True, 94, lambda it, r: done.append(dict(idx=it['idx'], n_tokens=r['n_tokens'], hit_cap=r['hit_cap'], sec_decode=r['sec_decode'])))
    except Stop: pass
    el = time.time() - T0; ntok = sum(d['n_tokens'] for d in done) + sum(n for _, n in last.get('act', []))
    res['gen'] = dict(B=24, items=8, wall_s=el, finished=done, unfinished_tokens=last.get('act', []), total_tokens=ntok, tok_per_s=ntok / el, all_finished=len(done) == 8, limit_min=a.gen_min)
    print('[p1] gen', json.dumps(res['gen']), flush=True); save()
print('[p1] done'); save()
