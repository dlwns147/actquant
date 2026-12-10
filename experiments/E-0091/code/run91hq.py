"""E-0091 hybrid W4 arms (Qwen3.5-4B) on engine93hq.EnginePKQ (E-0093 step 13; read-only): packed W4 (awqclipstd, W4Swap packed), packed KIVI + Hadamard KV,
fp32 GDN state (PACE48 codec applied as fake in kv2p). --arm kv2p = W4 + KV2 + PACE48, kv3 = W4 + KV3, kv4 = W4 + KV4. Same items / caps / n (plan6.json) / non-thinking
protocol / row format as run91hf.py. Per cell and attempt: layout bytes (W4 packed + other weights + KV alloc + state; state also at the PACE48 codec bytes) and measured peak.
Rows -> <out>/hybrid/<arm>.jsonl (resumable by id); timing -> <out>/hybrid/timing_<arm>_<part>.jsonl."""
import argparse, json, os, time
import torch
p = argparse.ArgumentParser(); p.add_argument('--out', required=True); p.add_argument('--arm', required=True, choices=['kv2p', 'kv3', 'kv4'])
p.add_argument('--sel', required=True, choices=['smoke', 'all']); p.add_argument('--part', default='0/1'); p.add_argument('--B', type=int, default=0)
p.add_argument('--cap_override', type=int, default=0); p.add_argument('--mem_gib', type=float, default=88.0); p.add_argument('--tag', default='')
p.add_argument('--graph', action='store_true'); a = p.parse_args()
torch.cuda.set_per_process_memory_fraction(min(1.0, a.mem_gib * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory))
import arms68 as R, mathscore as M, hyb93b as H, engine93hq as Q
E91 = '/SSD/actquant_rloop/work/rloop/experiments/E-0091'; I = '/SSD/actquant_rloop/E-0091/items'; t00 = time.time(); pi, pn = map(int, a.part.split('/'))
bits = {'kv2p': 2, 'kv3': 3, 'kv4': 4}[a.arm]; pace_on = a.arm == 'kv2p'; arm = {'kv2p': 'w4kv2pace', 'kv3': 'w4kv3', 'kv4': 'w4kv4'}[a.arm]
if a.sel == 'smoke': its = json.load(open(f'{I}/r5_smoke_hybrid.json'))
else:
    its = json.load(open(f'{I}/r5_hybrid.json')); n = json.load(open(f'{E91}/results/plan6.json'))['n_rest']['hybrid']
    its = [x for x in its if x['order'] < 8 + n[x['cell']]]
its = [x for x in its if x['order'] % pn == pi]
if a.cap_override: [x.update(cap=a.cap_override) for x in its]
os.makedirs(f'{a.out}/hybrid', exist_ok=True); fn = f'{a.out}/hybrid/{a.arm}{a.tag}.jsonl'
model, tok = R.load_model(os.environ['M4B']); tok.padding_side = 'left'; assert tok.pad_token_id == M.EOT and tok.eos_token_id == M.IM_END
ws = R.set_weights(model, 'awqgptq4')                                     # $QW = the awqclipstd build
pace = R.calibrate_pace(model, tok)[0] if pace_on else None
sw = Q.W4Swap(model, os.environ['W4Q'], keep_fake=True); wck = sw.check(); sw.drop_fake(); del ws   # check() needs the fake weights; drop them after
for q in model.parameters(): q.requires_grad_(False)
import gc; gc.collect(); torch.cuda.empty_cache()
w4b = sw.nbytes(); other = sum(t.numel() * t.element_size() for t in list(model.parameters()) + list(model.buffers())) - w4b
rt = R.ArmRuntime(model, 'a4' if pace_on else 'a0', pace)
att = H.Engine(model).att; kvb = {i: bits for i in att}
tc = model.config.get_text_config(); MF, nkv, D = H.MF, tc.num_key_value_heads, tc.head_dim
rec_slot = (len(tc.layer_types) - len(att)) * tc.linear_num_value_heads * tc.linear_key_head_dim * tc.linear_value_head_dim * 4   # fp32 recurrent bytes per slot
bpv = pace.bits_per_value(tc.linear_key_head_dim, tc.linear_value_head_dim) if pace_on else 32.0
t_load = time.time() - t00; model_gib = torch.cuda.memory_allocated() / 2 ** 30
print(f'[e91h-{a.arm}] ready {t_load:.0f}s model {model_gib:.2f} GiB wcheck {wck} items {len(its)} part {a.part}', flush=True)
def choose(lg, it, n):
    s = lg.float(); lp = torch.log_softmax(s, -1); tv = torch.topk(s, 2, -1).values
    it['ent'].append(float(-(lp.exp() * lp).sum())); it['marg'].append(float(tv[0] - tv[1])); it['lp'].append(float(lp.max())); return int(s.argmax())
for cell in ('A', 'B'):
    grp = sorted([x for x in its if x['cell'] == cell], key=lambda x: x['order'])
    if not grp: continue
    cap = grp[0]['cap']; B = None
    while True:
        done = {json.loads(l)['id'] for l in open(fn)} if os.path.exists(fn) else set(); todo = [x for x in grp if x['id'] not in done]
        if not todo: break
        items = [dict(ids=tok(x['prompt'], add_special_tokens=False).input_ids, cap=cap, key=x['idx'], x=x, stops=(M.IM_END,), ent=[], marg=[], lp=[]) for x in todo]
        Tmax = ((max(len(i['ids']) for i in items) + cap + 16 + 511) // 512) * 512
        if B is None:
            Tcap = ((Tmax + 1023) // 1024) * 1024
            slot = (len(att) * nkv * (D * Tcap * bits // 8 + D * (Tcap // 32) * 4 + Tcap * D * bits // 8 + Tcap * (D // 32) * 4 + 2 * Q.W * D * 2) + rec_slot) / 2 ** 30
            B = a.B or max(1, min(len(items), int((a.mem_gib - model_gib - 8) / (slot * 1.25) // 1)))
            if B > 32: B = B // 32 * 32
        Bu = min(B, len(items)); tg = time.time(); torch.cuda.reset_peak_memory_stats(); err = None
        eng = Q.EnginePKQ(model, kvb=kvb, pace_on=pace_on, graph=a.graph, pace=pace)
        def on_done(it, Bu=Bu):
            x, g = it['x'], it['_gen']; stop = bool(g) and g[-1] == M.IM_END; body = g[:-1] if stop else g
            with open(fn, 'a') as f:
                f.write(json.dumps(dict(model='hybrid', engine='e93hq-' + a.arm, arm=arm, task=x['task'], cell=x['cell'], L=x['cell'], tier=x['tier'], phase=x['phase'], order=x['order'], id=x['id'], idx=x['idx'],
                        website=x.get('website'), gold=x['gold'], cap=cap, gen_ids=g, n_tokens=len(g), hit_cap=not stop, stop=M.IM_END if stop else None, prompt_len=len(it['ids']),
                        margins=[round(v, 2) for v in it['marg']], lps=[round(v, 3) for v in it['lp']], ents=[round(v, 3) for v in it['ent']],
                        first_margin=round(it['marg'][0], 2), text=tok.decode(body, skip_special_tokens=True), B=Bu)) + '\n')
        try:
            with torch.no_grad(), rt.context(): eng.run(items, Bu, Tmax, choose, on_done=on_done, log=lambda m: print(m, flush=True))
        except torch.OutOfMemoryError: err = 'oom'
        peak = torch.cuda.max_memory_allocated() / 2 ** 30
        sls = getattr(eng, '_slices', []); lay = eng.layout_bytes(sls) if sls else dict(kv=None, state=None); nsl = (Bu + MF - 1) // MF
        st_codec = None if lay['state'] is None else lay['state'] - nsl * MF * rec_slot + int(nsl * MF * rec_slot * bpv / 32)
        L = dict(w4_packed=w4b, other_weights=other, kv_alloc=lay['kv'], state_alloc_fp32=lay['state'], state_at_codec=st_codec)
        L['total_alloc'] = None if lay['kv'] is None else w4b + other + lay['kv'] + lay['state']
        L['total_codec'] = None if lay['kv'] is None else w4b + other + lay['kv'] + st_codec
        with open(f'{a.out}/hybrid/timing_{a.arm}{a.tag}_{pi}of{pn}.jsonl', 'a') as f:
            f.write(json.dumps(dict(arm=arm, cell=cell, cap=cap, n=len(todo), B=Bu, slices=nsl, Tmax=Tmax, sec=time.time() - tg, peak_gib=peak, model_gib=model_gib, bits_per_value_state=bpv,
                                    layout=L, layout_gib={k: (v / 2 ** 30 if v else v) for k, v in L.items()}, err=err, load_sec=t_load, wcheck=wck, graph=a.graph, end=time.time())) + '\n')
        print(f'[e91h-{a.arm}] cell {cell} B={Bu} n={len(todo)} {time.time() - tg:.0f}s peak {peak:.1f} GiB layout {L["total_codec"] and L["total_codec"] / 2 ** 30:.1f} GiB err={err}', flush=True)
        del eng; gc.collect(); torch.cuda.empty_cache()
        if err:
            if Bu == 1: raise SystemExit('OOM at B=1')
            B = max(1, Bu // 2); continue
        break
print(f'[e91h-{a.arm}] finished {time.time() - t00:.0f}s', flush=True)
