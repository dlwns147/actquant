"""E-0097 copy of E-0096 run96.py; only change: --items <json> (default = E-0090 items.json, unchanged). Used on results/items/new200.json."""
"""E-0096 hybrid MATH thinking table (Qwen3.5-4B) on the batch-invariant hybrid engines. Items / prompt / sampler / cap = E-0090 phase A:
200 items of E-0090/results/items/items.json, chat template enable_thinking=True, E-0064 per-item seeded sampler (T 1, top-k 20, top-p .95, one float64 draw per step,
seed 64000 + idx, same warpers and inverse CDF as sampler.SeededSampler), cap 32,768, stop <|im_end|>.
Arms: fp = hyb93b.Engine BF16 (weights, KV, fp32 state); kv4 / kv3 / kv2p = engine93hq.EnginePKQ, W4 awqclipstd packed + KIVI + Hadamard (+ PACE48 on kv2p), as E-0091 run91hq.py.
Rows -> <out>/<arm>.jsonl (resume by item id); timing/layout -> <out>/timing_<arm>_<part>.jsonl. B from measured memory, halved on OOM (resume)."""
import argparse, json, os, time, gc
import torch
p = argparse.ArgumentParser(); p.add_argument('--out', required=True); p.add_argument('--arm', required=True, choices=['fp', 'kv4', 'kv3', 'kv2p', 'kv2', 'pick', 'pg', 'w4fp'])
p.add_argument('--sel', required=True, choices=['smoke', 'all']); p.add_argument('--B', type=int, default=0); p.add_argument('--cap', type=int, default=32768)
p.add_argument('--mem_gib', type=float, default=88.0); p.add_argument('--tag', default=''); p.add_argument('--items', default=''); p.add_argument('--nitems', type=int, default=0); p.add_argument('--shard', default=''); p.add_argument('--pick', default=''); p.add_argument('--name', default=''); a = p.parse_args()
assert a.sel == 'smoke' or a.cap == 32768
torch.cuda.set_per_process_memory_fraction(min(1.0, a.mem_gib * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory))
import engine97 as E97
import arms68 as R, mathscore as M, hyb93b as H
from sampler import SEED_BASE, reference_warpers, inverse_cdf
E90 = '/SSD/actquant_rloop/work/rloop/experiments/E-0090'; t00 = time.time()
its = json.load(open(a.items or f'{E90}/results/items/items.json'))
if a.sel == 'smoke': its = its[:(a.nitems or 4)]
elif a.nitems: its = its[:a.nitems]
if a.shard: _k, _n = map(int, a.shard.split('/')); its = [x for j, x in enumerate(its) if j % _n == _k]   # exec_6: item j goes to shard j mod n
os.makedirs(a.out, exist_ok=True); fn = f'{a.out}/{a.name or a.arm}{a.tag}.jsonl'
fp = a.arm == 'fp'; kvfp = a.arm in ('fp', 'w4fp'); bits = {'kv4': 4, 'kv3': 3, 'kv2p': 2, 'kv2': 2}.get(a.arm); pace_on = a.arm == 'kv2p'
PK = json.load(open(a.pick)) if a.pick else None   # exec_7: arm pick = per-layer (K, V) widths from the pick file; arm pg = progressive KV4->KV2 with s from the pick file (prompt reservation 1,414 as in the memory function)
model, tok = R.load_model(os.environ['M4B']); tok.padding_side = 'left'; assert tok.pad_token_id == M.EOT and tok.eos_token_id == M.IM_END
ws = R.set_weights(model, 'bf16' if fp else 'awqgptq4')
if fp:
    import torch as _t; wck = None; w4b = 0; pace = None
    for q in model.parameters(): q.requires_grad_(False)
    rt = R.ArmRuntime(model, 'a0', None); eng_cls = None
else:
    import engine93hq as Q
    pace = R.calibrate_pace(model, tok)[0] if pace_on else None
    sw = Q.W4Swap(model, os.environ['W4Q'], keep_fake=True); wck = sw.check(); sw.drop_fake(); del ws
    for q in model.parameters(): q.requires_grad_(False)
    gc.collect(); torch.cuda.empty_cache(); w4b = sw.nbytes()
    rt = R.ArmRuntime(model, 'a4' if pace_on else 'a0', pace)
att = H.Engine(model).att; tc = model.config.get_text_config(); MF, nkv, D = H.MF, tc.num_key_value_heads, tc.head_dim
other = sum(t.numel() * t.element_size() for t in list(model.parameters()) + list(model.buffers())) - w4b
rec_slot = (len(tc.layer_types) - len(att)) * tc.linear_num_value_heads * tc.linear_key_head_dim * tc.linear_value_head_dim * 4
bpv = pace.bits_per_value(tc.linear_key_head_dim, tc.linear_value_head_dim) if pace_on else 32.0
t_load = time.time() - t00; model_gib = torch.cuda.memory_allocated() / 2 ** 30
warp = reference_warpers(); gens = {}
print(f'[e96-{a.arm}] ready {t_load:.0f}s model {model_gib:.2f} GiB wcheck {wck} items {len(its)}', flush=True)

def choose(lg, it, n):
    s = lg.float().reshape(1, -1); lp = torch.log_softmax(s, -1); tv = torch.topk(s, 2, -1).values
    it['ent'].append(float(-(lp.exp() * lp).sum())); it['marg'].append(float(tv[0, 0] - tv[0, 1]))
    pr = torch.softmax(warp(None, s), -1)
    g = it['gen']; u = torch.rand(1, generator=g, dtype=torch.float64)
    j = int(inverse_cdf(pr, u)[0]); it['lp'].append(float(torch.log(pr[0, j].clamp_min(1e-30)))); return j

for k in range(1):
    done = lambda: {json.loads(l)['id'] for l in open(fn)} if os.path.exists(fn) else set()
    B = None; cap = a.cap
    while True:
        d = done(); todo = [x for x in its if x['id'] not in d]
        if not todo: break
        # the per-item generator restarts from its seed on every (re)start of an item: items are never resumed mid-way
        items = [dict(ids=tok(tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids,
                      cap=cap, key=x['idx'], x=x, stops=(M.IM_END,), ent=[], marg=[], lp=[], gen=torch.Generator().manual_seed(SEED_BASE + int(x['idx']))) for x in todo]
        Tmax = ((max(len(i['ids']) for i in items) + cap + 16 + 511) // 512) * 512; Tcap = ((Tmax + 1023) // 1024) * 1024
        if kvfp: slot = (len(att) * 2 * nkv * D * Tmax * 2 + rec_slot) / 2 ** 30
        elif a.arm == 'pick': slot = (sum(nkv * (D * Tcap * bk // 8 + D * (Tcap // 32) * 4 + Tcap * D * bv // 8 + Tcap * (D // 32) * 4 + 2 * Q.W * D * 2) for bk, bv in zip(PK['K'], PK['V'])) + len(att) * 0 + rec_slot) / 2 ** 30
        elif a.arm == 'pg':
            T4 = PK['T4']; slot = (len(att) * nkv * (D * T4 * 4 // 8 + D * (T4 // 32) * 4 + T4 * D * 4 // 8 + T4 * (D // 32) * 4 + D * Tcap * 2 // 8 + D * (Tcap // 32) * 4 + Tcap * D * 2 // 8 + Tcap * (D // 32) * 4 + 2 * Q.W * D * 2) + rec_slot) / 2 ** 30
        else: slot = (len(att) * nkv * (D * Tcap * bits // 8 + D * (Tcap // 32) * 4 + Tcap * D * bits // 8 + Tcap * (D // 32) * 4 + 2 * Q.W * D * 2) + rec_slot) / 2 ** 30
        if B is None:
            B = a.B or max(1, min(len(items), int((a.mem_gib - model_gib - 8) / (slot * 1.25) // 1)))
            if B > 32: B = B // 32 * 32
        Bu = min(B, len(items)); tg = time.time(); torch.cuda.reset_peak_memory_stats(); err = None
        if a.arm == 'pg':
            import engine97pg as PG97
            assert max(len(i['ids']) for i in items) <= 1414, 'prompt longer than the 1,414 reservation of the memory function'
            eng = PG97.EnginePG97(model, PK['s'], 1414, cap, pace_on=False, graph=False, pace=None)
        elif a.arm == 'pick': eng = E97.EnginePKQ97(model, kvb={att[j]: (PK['K'][j], PK['V'][j]) for j in range(len(att))}, pace_on=False, graph=False, pace=None)
        else: eng = H.Engine(model, kvb=None, pace_on=False) if kvfp else E97.EnginePKQ97(model, kvb={i: (2, 2) for i in att}, pace_on=False, graph=False, pace=None) if a.arm == 'kv2' else Q.EnginePKQ(model, kvb={i: bits for i in att}, pace_on=pace_on, graph=False, pace=pace)
        if kvfp: eng.pad_id = M.EOT
        def on_done(it, Bu=Bu):
            x, g = it['x'], it['_gen']; stop = bool(g) and g[-1] == M.IM_END
            with open(fn, 'a') as f:
                f.write(json.dumps(dict(model='hybrid', engine='e96-' + a.arm, arm=a.arm, bench='math', id=x['id'], idx=x['idx'], gold=x['gold'], level=x['level'], subject=x['subject'], cap=cap,
                        n_tokens=len(g), gen_ids=g, hit_cap=not stop, prompt_len=len(it['ids']), margins=[round(v, 2) for v in it['marg']], lps=[round(v, 3) for v in it['lp']],
                        ents=[round(v, 3) for v in it['ent']], text=tok.decode(g, skip_special_tokens=False), B=Bu)) + '\n')
        try:
            with torch.no_grad(), rt.context(): eng.run(items, Bu, Tmax, choose, on_done=on_done, log=lambda m: print(m, flush=True))
        except torch.OutOfMemoryError: err = 'oom'
        peak = torch.cuda.max_memory_allocated() / 2 ** 30; nsl = (Bu + MF - 1) // MF
        if kvfp:
            kv = nsl * MF * len(att) * 2 * nkv * D * Tmax * 2; stt = nsl * MF * rec_slot; L = dict(w4_packed=w4b, other_weights=other, kv_alloc=kv, state_alloc_fp32=stt, state_at_codec=stt)
            L['total_alloc'] = L['total_codec'] = w4b + other + kv + stt
        else:
            sls = getattr(eng, '_slices', []); lay = eng.layout_bytes(sls) if sls else dict(kv=None, state=None)
            st_codec = None if lay['state'] is None else lay['state'] - nsl * MF * rec_slot + int(nsl * MF * rec_slot * bpv / 32)
            L = dict(w4_packed=w4b, other_weights=other, kv_alloc=lay['kv'], state_alloc_fp32=lay['state'], state_at_codec=st_codec)
            L['total_alloc'] = None if lay['kv'] is None else w4b + other + lay['kv'] + lay['state']; L['total_codec'] = None if lay['kv'] is None else w4b + other + lay['kv'] + st_codec
        with open(f'{a.out}/timing_{a.name or a.arm}{a.tag}.jsonl', 'a') as f:
            f.write(json.dumps(dict(arm=a.arm, cap=cap, n=len(todo), B=Bu, slices=nsl, Tmax=Tmax, sec=time.time() - tg, peak_gib=peak, model_gib=model_gib, layout=L,
                                    layout_gib={k: (v / 2 ** 30 if v else v) for k, v in L.items()}, err=err, wcheck=wck, end=time.time())) + '\n')
        print(f'[e96-{a.arm}] B={Bu} n={len(todo)} {time.time() - tg:.0f}s peak {peak:.1f} GiB err={err}', flush=True)
        del eng; gc.collect(); torch.cuda.empty_cache()
        if err:
            if Bu == 1: raise SystemExit('OOM at B=1')
            B = max(1, Bu // 2); continue
        break
print(f'[e96-{a.arm}] finished {time.time() - t00:.0f}s', flush=True)
