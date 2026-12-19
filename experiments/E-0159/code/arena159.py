"""E-0159 p1 step 3: measured per-sequence memory of the packed engine (E-0126 engine98y, K3 KV, plan row) at batch B and total length T (forced: no stop tokens, every sequence ends at exactly T tokens).
usage (gs15 aqrl_main, envp159.sh): python arena159.py <ROW> <B> <T> <out.json>
Reports: live resident state bytes per row from the live tensors (codes + aux + PW queue) against the ledger formula, the engine's own arena (slice alloc / row, decode scratch / row, conv state / row, KV bytes at Tcap),
torch peak allocated and peak reserved during the run minus the weights, and the device-level peak (cudaMemGetInfo polled every 0.25 s) minus the device use after the weights were loaded; per sequence = / B."""
import os, sys, json, hashlib, math, threading, time
row, B, T, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
os.environ['E93_MF'] = str(B); os.environ['E126_S'] = '1'; os.environ['E126_AUTO'] = '/SSD/actquant_rloop/E-0159/auto159.json:auto_max'
import arms126; arms126.pre(row)
import engine98y as EY
arms126.add()
import engine98u as EU, engine98t as ET, engine98i as EI, engine98f as EF, packed98 as P, torch, gc
import hyb93b as H, gen98 as G98, lib97, mathscore as M, sched98t
from sampler import SEED_BASE
from run98t import load_items
its = load_items('/SSD/actquant_rloop/E-0132/items/fresh120_p12.json', B)
label, kv_pick, state, entry = G98.resolve(row)
model, tok, rt, wck = lib97.load(); att = H.Engine(model).att
torch.cuda.synchronize(); w0 = torch.cuda.memory_allocated(); dev_total = torch.cuda.mem_get_info()[1]; dev_after_weights = dev_total - torch.cuda.mem_get_info()[0]
eng, ctx = EI.build(model, tok, att, label, kv_pick, state, graph=True)
st = eng.state_store; rec = dict(row=row, B=B, T=T, label=label, splan=EY.SPLAN, gpu=torch.cuda.get_device_name(), weights_alloc=int(w0), dev_after_weights=int(dev_after_weights))
rec['plan_sha256'] = hashlib.sha256(open(EY.SPLAN, 'rb').read()).hexdigest()
rec['kv_seq_bytes_Tcap'] = int(P.seq_bytes(eng, P.up(T, 1024)))
rec['state_bytes_per_seq_engine'] = int(st.bytes_per_seq()) if hasattr(st, 'bytes_per_seq') else 0
if hasattr(st, 'slices'): st.slices = []
gc.collect(); torch.cuda.synchronize(); d0 = torch.cuda.memory_allocated()
sl = eng.slice_cls(eng, P.up(T, 1024)); torch.cuda.synchronize(); d1 = torch.cuda.memory_allocated()
rec['slice_alloc_per_row'] = (d1 - d0) / EF.MF; rec['MF'] = int(EF.MF)
rec['scratch_per_row'] = EU.scratch_bytes(eng) / EF.MF
gd = [m for m in model.modules() if type(m).__name__.endswith('GatedDeltaNet')]
rec['conv_state_bytes_per_row'] = int(sum(m.conv1d.weight.shape[0] * m.conv1d.weight.shape[2] * m.conv1d.weight.element_size() for m in gd))
Sd = sl.state['S']; lay = st.lay; keys = sorted(lay); ca = qb = 0; widths = {}
for n_, j in enumerate(keys):
    d = Sd[j] if isinstance(Sd, dict) else Sd[n_]
    ca += int(d['codes'].shape[-1]) * d['codes'].element_size() + int(d['aux'].shape[-1]) * d['aux'].element_size()
    qb += sum(int(d[k].numel() * d[k].element_size()) for k in ('qp', 'qps', 'qv', 'qvs')) / EF.MF
    for h in lay[j].heads: widths[int(h[0])] = widths.get(int(h[0]), 0) + 1
D = 128; QPH = 8 * (D + D + 8)
hb = lambda b: 4 * D * D if b == 32 else 2 * D * D if b == 16 else b * D * D // 8 + 2 * D + (2 * D * D // 32 if b == 2 else 2 * D)
ledger = sum(c * hb(w) for w, c in widths.items()) + QPH * 768 + 96
rec.update(live_width_hist=widths, live_codes_aux_bytes_per_row=ca, live_queue_bytes_per_row=qb, live_state_bytes_per_row=ca + qb, ledger_bytes=ledger, ledger_minus_live=ledger - (ca + qb), ledger_side_bytes_not_resident=96)
del sl; gc.collect()
ids_l = []; items = []
for x in its:
    ids = tok(tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids
    items.append(dict(ids=ids, cap=T - len(ids), key=x['idx'], x=x, stops=(), ent=[], marg=[], lp=[], gen=torch.Generator().manual_seed(SEED_BASE + int(x['idx'])))); ids_l.append(len(ids))
rec['n_in_min_max'] = [min(ids_l), max(ids_l)]
mx = [0]; stop = [False]
def poll():
    while not stop[0]:
        mx[0] = max(mx[0], dev_total - torch.cuda.mem_get_info()[0]); time.sleep(0.25)
th = threading.Thread(target=poll, daemon=True); th.start()
torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); a0 = torch.cuda.memory_allocated(); t0 = time.time()
smp = ET.Sampler('prod')
with torch.no_grad(), rt.context(), ctx():
    sched98t.run(eng, items, B, T, smp, on_done=None, window=0.0, log=lambda m: None)
torch.cuda.synchronize(); stop[0] = True; th.join()
ng = [len(i.get('_gen', [])) for i in items]
rec.update(alloc_before_run=int(a0), peak_alloc=int(torch.cuda.max_memory_allocated()), peak_reserved=int(torch.cuda.max_memory_reserved()), dev_peak_used=int(mx[0]), wall=time.time() - t0,
           n_gen_min_max_mean=[min(ng), max(ng), sum(ng) / len(ng)], total_len_min_max=[min(a + b for a, b in zip(ng, ids_l)), max(a + b for a, b in zip(ng, ids_l))])
rec['peak_alloc_minus_weights_per_seq'] = (rec['peak_alloc'] - w0) / B; rec['dev_peak_minus_after_weights_per_seq'] = (mx[0] - dev_after_weights) / B
json.dump(rec, open(out, 'w'), indent=1, default=str); print(json.dumps(rec, indent=1, default=str)[:3500])
