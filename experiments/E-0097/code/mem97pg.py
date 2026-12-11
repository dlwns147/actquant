"""E-0097 exec_4: memory of the progressive arm at B 16 (deployment size: reservation = longest of the 200 items + 32,768, MF patched to 16 as mem97).
(1) allocated KV bytes for several s (formula check = layer buffers: 4-bit set at T4 + 2-bit set at Tcap), (2) extra peak at the switch: torch peak allocated during requant_row minus allocated before it,
at B 16 with 16 synthetic prompts of 832 tokens, s = 64 and s = 2,048 (the transient is set by the chunk size 4,096 and `done`)."""
import json, os, gc, time, torch
B = 16
import hyb93b as H, hyb93hp as HP, engine93hq as Q, engine97 as E, engine97pg as PG
for m in (H, HP, Q, E, PG): m.MF = B
import lib97 as L
OUT = os.environ['E97'] + '/results/mem'; os.makedirs(OUT, exist_ok=True); GiB = 2 ** 30
model, tok, rt, wck = L.load(); att = H.Engine(model).att
its, ids = L.items(tok, 200); maxp = max(len(i) for i in ids); CAP = 32768; Tmax = ((maxp + CAP + 16 + 511) // 512) * 512
res = dict(B=B, maxprompt=maxp, Tmax=Tmax, alloc=[], switch=[])
for S in (1024, 2048, 4096, 8192, 12288, 16384):
    eng = PG.EnginePG97(model, S, maxp, CAP); sl = PG.PKSlicePG97(eng, Tmax); nb = sl.nbytes()
    L0 = sl.cache.layers[att[0]]
    res['alloc'].append(dict(s=S, T4=sl.T4, Tcap=sl.Tcap, kv_gib=nb['kv'] / GiB, state_gib=nb['state'] / GiB, kv4_bytes_layer=sum(t.numel() * t.element_size() for t in (L0.kc, L0.kx, L0.km, L0.vc, L0.vx, L0.vm)),
                             kv2_bytes_layer=sum(t.numel() * t.element_size() for t in (L0.b2.kc, L0.b2.kx, L0.b2.km, L0.b2.vc, L0.b2.vx, L0.b2.vm))))
    print(res['alloc'][-1], flush=True); del eng, sl, L0; gc.collect(); torch.cuda.empty_cache()
oreq = PG.PKLayerPG97.requant_row; ev = []
def req(self, r, done):
    torch.cuda.synchronize(); a0 = torch.cuda.memory_allocated(); torch.cuda.reset_peak_memory_stats(); t0 = time.time()
    oreq(self, r, done); torch.cuda.synchronize(); ev.append(dict(row=r, done=done, extra_peak_mib=(torch.cuda.max_memory_allocated() - a0) / 2 ** 20, sec=time.time() - t0))
PG.PKLayerPG97.requant_row = req
for S in (64, 2048):
    g = torch.Generator().manual_seed(97); gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize(); base = torch.cuda.memory_allocated(); ev.clear(); torch.cuda.reset_peak_memory_stats()
    eng = PG.EnginePG97(model, S, maxp, CAP)
    its_ = [dict(ids=torch.randint(1000, 150000, (832,), generator=g).tolist(), cap=S + 3, key=i, stops=()) for i in range(B)]
    with torch.no_grad(), rt.context(): eng.run(its_, B, Tmax, lambda lg, it, n: int(torch.argmax(lg)), on_done=lambda it: None)
    peak = torch.cuda.max_memory_allocated(); nb = eng.layout_bytes(eng._slices)
    res['switch'].append(dict(s=S, n_switch=len(eng.switch_log), done=sorted({d for _, _, d in eng.switch_log}), max_extra_peak_mib=max(e['extra_peak_mib'] for e in ev), mean_sec_per_layer_row=sum(e['sec'] for e in ev) / len(ev),
                              run_peak_gib=peak / GiB, base_gib=base / GiB, kv_alloc_gib=nb['kv'] / GiB, state_alloc_gib=nb['state'] / GiB, ev_first=ev[:2]))
    print(res['switch'][-1], flush=True); del eng; gc.collect(); torch.cuda.empty_cache()
json.dump(res, open(OUT + '/mem97pg.json', 'w'), indent=1); print('DONE')
