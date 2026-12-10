"""E-0093 step 13 speed / memory of engine93hq at B = 50 (E-0090 items 0..49), 32K caps (Tmax = max prompt + 32,768), greedy, no stop,
--n new tokens per item. Weights: packed awqclipstd W4 only (fake copies released before the peak is reset).
--arm kv4 | kv3 | kv2p, --mode eager | graph. One mode per process (clean peak).
Layout byte count = W4 packed tensors + the other model tensors (BF16 embeddings, lm_head, norms, in_proj_a / b, conv) +
KV (codes, max / min, BF16 ring, per slice and attention layer, formula) + state (fp32 recurrent + conv states, per slice).
The formula is checked against the allocated buffer sizes. measured = torch.cuda.max_memory_allocated over the run."""
import argparse, json, os, time
import torch
p = argparse.ArgumentParser(); p.add_argument('--n', type=int, default=1024); p.add_argument('--bs', type=int, default=50)
p.add_argument('--arm', default='kv2p', choices=['kv2p', 'kv3', 'kv4']); p.add_argument('--mode', default='eager', choices=['eager', 'graph'])
p.add_argument('--w4', default=os.environ.get('W4Q')); p.add_argument('--out', required=True); a = p.parse_args()
import arms68 as R, hyb93b as H, engine93hq as Q
pace_on = a.arm == 'kv2p'; bits = {'kv2p': 2, 'kv3': 3, 'kv4': 4}[a.arm]
model, tok = R.load_model(os.environ['M4B'])
ws = R.set_weights(model, 'awqgptq4')
pace = R.calibrate_pace(model, tok)[0] if pace_on else None
sw = Q.W4Swap(model, a.w4, keep_fake=False); sw.set('packed'); del ws
for q in model.parameters(): q.requires_grad_(False)
import gc; gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); base = torch.cuda.memory_allocated()
w4b = sw.nbytes(); other = sum(t.numel() * t.element_size() for t in list(model.parameters()) + list(model.buffers())) - w4b
rt = R.ArmRuntime(model, 'a4' if pace_on else 'a0', pace)
its = json.load(open(os.environ['E90'] + '/results/items/items.json'))[:a.bs]
ids = [tok(tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True))['input_ids'] for x in its]
att = H.Engine(model).att; kvb = {i: bits for i in att}
eng = Q.EnginePKQ(model, kvb=kvb, pace_on=pace_on, graph=a.mode == 'graph', pace=pace)
Tmax = ((max(map(len, ids)) + 32768 + 16 + 511) // 512) * 512
items = [dict(ids=x, cap=a.n, key=k) for k, x in enumerate(ids)]
torch.cuda.synchronize(); t0 = time.time()
with torch.no_grad(), rt.context():
    st = eng.run(items, a.bs, Tmax, H.greedy, log=lambda m: print(m, flush=True))
torch.cuda.synchronize(); wall = time.time() - t0
tc = model.config.get_text_config(); nsl = (a.bs + H.MF - 1) // H.MF; Tcap = ((Tmax + 1023) // 1024) * 1024; MF, nkv, D = H.MF, tc.num_key_value_heads, tc.head_dim
kv_f = len(att) * nsl * MF * nkv * (D * Tcap * bits // 8 + D * (Tcap // 32) * 4 + Tcap * D * bits // 8 + Tcap * (D // 32) * 4 + 2 * Q.W * D * 2)
sls = getattr(eng, '_slices', [])
alloc = eng.layout_bytes(sls) if sls else None
rec_f = (len(tc.layer_types) - len(att)) * nsl * MF * tc.linear_num_value_heads * tc.linear_key_head_dim * tc.linear_value_head_dim * 4
codec = None
if pace_on:
    bpv = pace.bits_per_value(tc.linear_key_head_dim, tc.linear_value_head_dim)
    codec = dict(bits_per_value=bpv, recurrent_bytes_if_packed=int(rec_f * bpv / 32), note='PACE48 resident bits (codes + side); the int8 decode buffer is extra')
layout = dict(w4_packed=w4b, other_weights=other, kv_formula=kv_f, kv_alloc=alloc['kv'] if alloc else None,
              state_alloc=alloc['state'] if alloc else None, recurrent_fp32_formula=rec_f)
layout['total'] = w4b + other + kv_f + (alloc['state'] if alloc else rec_f)
peak = torch.cuda.max_memory_allocated()
res = dict(mode=a.mode, arm=a.arm, B=a.bs, n=a.n, Tmax=Tmax, Tcap=Tcap, slices=nsl, wall_s=wall, tok_s=a.bs * a.n / wall, calls=st['calls'],
           peak_bytes=peak, peak_gib=peak / 2**30, base_bytes=base, layout=layout, layout_gib=layout['total'] / 2**30,
           peak_minus_layout_gib=(peak - layout['total']) / 2**30, kv_formula_eq_alloc=(alloc is not None and alloc['kv'] == kv_f),
           state_codec=codec, state='fp32' + (' (PACE48 codec applied as fake)' if pace_on else ''),
           gpu=torch.cuda.get_device_name(), graph=getattr(eng, 'graph_info', None))
json.dump(res, open(a.out, 'w'), indent=1); print('[bench13]', res, flush=True)
