"""E-0097 exec_1 deployment memory function. MF patched to B (16) in hyb93b / hyb93hp / engine93hq / engine97 so every KV buffer and the recurrent state have B rows (no MF = 32
padding); prompt reservation = longest prompt of the 200 E-0090 items, cap 32,768 -> Tmax, Tcap as run96. Synthetic prompts (P0 tokens, 16 rows), 6 decode steps (forced stop disabled).
Measured: torch peak allocated after reset at engine creation, minus the model's resident bytes, plus the resident bytes = the deployed peak of weights + state + KV + transients.
Model: peak = weights + B * rec_slot + c + B * sum_layers layer_bytes(Tcap, bk, bv); c fitted as the mean residual over the configs, residual per config reported."""
import json, os, sys, time, gc, torch
B = 16
import hyb93b as H, hyb93hp as HP, engine93hq as Q, engine97 as E
for m in (H, HP, Q, E): m.MF = B
import lib97 as L
OUT = os.environ['E97'] + '/results/mem'; os.makedirs(OUT, exist_ok=True)
model, tok, rt, wck = L.load(); att = H.Engine(model).att; tc = model.config.get_text_config(); nkv, D = tc.num_key_value_heads, tc.head_dim
its, ids = L.items(tok, 200); maxp = max(len(i) for i in ids); CAP = 32768
Tmax = ((maxp + CAP + 16 + 511) // 512) * 512; Tcap = ((Tmax + 1023) // 1024) * 1024
other = sum(t.numel() * t.element_size() for t in list(model.parameters()) + list(model.buffers()))
rec_slot = (len(tc.layer_types) - len(att)) * tc.linear_num_value_heads * tc.linear_key_head_dim * tc.linear_value_head_dim * 4
conv = None
GiB = 2 ** 30; P0 = 832
cfgs = {'kv4': ([4] * 8, [4] * 8), 'kv3': ([3] * 8, [3] * 8), 'kv2': ([2] * 8, [2] * 8), 'mixed': ([4, 2, 3, 4, 2, 3, 4, 2], [2, 4, 3, 2, 4, 3, 2, 4])}
def layer_bytes(T, bk, bv):
    return nkv * (D * T * bk // 8 + D * (T // 32) * 4 + T * D * bv // 8 + T * (D // 32) * 4 + 2 * HP.W * D * 2)
rows = []
for name, (ks, vs) in cfgs.items():
    g = torch.Generator().manual_seed(97); gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize(); base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats(); eng = E.EnginePKQ97(model, kvb=E.mixed(att, ks, vs))
    its_ = [dict(ids=torch.randint(1000, 150000, (P0,), generator=g).tolist(), cap=7, key=i, stops=()) for i in range(B)]
    st = {}
    def choose(lg, it, n): return int(torch.argmax(lg))
    def on_done(it): pass
    with torch.no_grad(), rt.context(): eng.run(its_, B, Tmax, choose, on_done=on_done)
    peak = torch.cuda.max_memory_allocated(); lay = eng.layout_bytes(eng._slices)
    pred_kv = B * sum(layer_bytes(Tcap, ks[j], vs[j]) for j in range(8)); state = B * rec_slot
    rows.append(dict(cfg=name, K=ks, V=vs, B=B, Tmax=Tmax, Tcap=Tcap, maxprompt=maxp, base_gib=base / GiB, peak_gib=peak / GiB, kv_alloc_gib=lay['kv'] / GiB, state_alloc_gib=lay['state'] / GiB,
                     pred_kv_gib=pred_kv / GiB, kv_formula_resid_bytes=lay['kv'] - pred_kv, state_formula_resid_bytes=lay['state'] - state))
    print(rows[-1], flush=True); del eng; gc.collect(); torch.cuda.empty_cache()
# fit: peak = base_weights + state + B*layers + c ; c = mean over configs
for r in rows: r['c_each_gib'] = r['peak_gib'] - r['base_gib'] - r['pred_kv_gib'] - B * rec_slot / GiB
c = sum(r['c_each_gib'] for r in rows) / len(rows)
for r in rows: r['model_peak_gib'] = r['base_gib'] + B * rec_slot / GiB + c + r['pred_kv_gib']; r['resid_gib'] = r['peak_gib'] - r['model_peak_gib']
json.dump(dict(B=B, c_gib=c, weights_gib=other / GiB, rec_slot_gib=rec_slot / GiB, rows=rows), open(OUT + '/mem97.json', 'w'), indent=1)
print('c', c)
