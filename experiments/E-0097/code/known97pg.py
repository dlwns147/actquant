"""E-0097 exec_4 known answers for engine97pg (arm 6). Output results/smoke/known97pg.json.
 (a) stored K / V after the switch == the fake quantizer: [0, d_switch) = fq2(rot(bf16(fq4(Kraw) @ H^T))), later positions = fq2(Kraw); 2 prompts, s = 96, 300 decode steps, B 2.
 (b) s >= generation cap: tokens and per-step max logits identical to engine97 uniform KV4 (8 items, cap 2,048).
 (c) B 1 vs B 16, 8 items, cap 2,048, s = 512 (switch happens; T4 < Tcap)."""
import json, os, time, torch
import lib97 as L, engine97 as E, engine97pg as PG, hyb93b as H, hyb93hp as HP
from e61 import fq_masked, fq_asym
OUT = os.environ['E97'] + '/results/smoke'; os.makedirs(OUT, exist_ok=True)
t0 = time.time(); model, tok, rt, wck = L.load(); att = H.Engine(model).att
its, ids = L.items(tok, 8); res = dict(wcheck=wck, att=att)
def same(a, b):
    r = []
    for x, y in zip(a, b):
        n = min(len(x['gen']), len(y['gen'])); first = next((i for i in range(n) if x['gen'][i] != y['gen'][i]), None)
        r.append(dict(len_a=len(x['gen']), len_b=len(y['gen']), tokens_equal=x['gen'] == y['gen'], first_diff=first, mx_equal=x['mx'] == y['mx'],
                      max_abs_mx=max((abs(p - q) for p, q in zip(x['mx'], y['mx'])), default=0.0)))
    return r
# (a) stored codes
rec = {}; orig = E.PKLayer97._put; inreq = [False]; oreq = PG.PKLayerPG97.requant_row
def spy(self, rows, K, V, o, e):
    if not inreq[0]:
        r = rows.start // self.nkv; d = rec.setdefault((id(self), r), dict(K=[], V=[], bits=[]))
        d['K'].append(K.detach().clone()); d['V'].append(V.detach().clone()); d['bits'].append((o, e, self.bk))
    return orig(self, rows, K, V, o, e)
def req(self, r, done):
    inreq[0] = True
    try: return oreq(self, r, done)
    finally: inreq[0] = False
E.PKLayer97._put = spy; PG.PKLayerPG97.requant_row = req
P0 = max(len(i) for i in ids[:2]); eng = PG.EnginePG97(model, 96, P0, 300)
out = L.greedy_run(eng, rt, ids[:2], 2, 300)
E.PKLayer97._put = orig; PG.PKLayerPG97.requant_row = oreq
sl = eng._slices[0]; rows = []; sw = {r: d for r, _, d in eng.switch_log}
for i in att:
    Ly = sl.cache.layers[i]
    for r in range(2):
        raw4 = rec[(id(Ly), r)]                     # base-set inputs (phase 0) of the row
        ds = sw[r]; Kr = torch.cat(raw4['K'], 1); Vr = torch.cat(raw4['V'], 1)
        assert raw4['bits'][-1][1] == ds, (raw4['bits'][-1], ds)             # the 4-bit set was packed exactly up to the switch point
        Hm = HP.hadamard(Ly.D, Kr.device)
        K4 = fq_masked(Kr[None], 4, 32, -2, None)[0]; V4 = fq_asym(Vr[None], 4, 32, -1)[0]
        expK = [fq_masked(HP.rot((K4.float() @ Hm.t()).to(torch.bfloat16))[None], 2, 32, -2, None)[0]]; expV = [fq_asym(HP.rot((V4.float() @ Hm.t()).to(torch.bfloat16))[None], 2, 32, -1)[0]]
        rb = rec[(id(Ly.b2), r)]; n = ds + sum(k.shape[1] for k in rb['K'])
        if rb['K']:
            expK.append(fq_masked(torch.cat(rb['K'], 1)[None], 2, 32, -2, None)[0]); expV.append(fq_asym(torch.cat(rb['V'], 1)[None], 2, 32, -1)[0])
        eK, eV = torch.cat(expK, 1), torch.cat(expV, 1); Kd, Vd = Ly.b2.deq_row(r, n)
        rows.append(dict(layer=i, row=r, switch_done=ds, ntok=n, k_diff=int((Kd.view(torch.int16) != eK.view(torch.int16)).sum()), v_diff=int((Vd.view(torch.int16) != eV.view(torch.int16)).sum()),
                         k4_vs_2_mean_abs=float((K4[:, :ds].float() - Kd[:, :ds].float()).abs().mean())))
res['a_rows'] = rows; res['a_switch_log'] = eng.switch_log; res['a_gen_len'] = [len(o['gen']) for o in out]
res['a_pass'] = all(x['k_diff'] == 0 and x['v_diff'] == 0 for x in rows) and len(rows) == 2 * len(att) and len(eng.switch_log) == 2; print('(a)', res['a_pass'], eng.switch_log, flush=True); json.dump(res, open(OUT + '/known97pg_a.json', 'w'), indent=1)
print([ (x['layer'],x['row'],x['ntok'],x['k_diff'],x['v_diff']) for x in rows][:16], flush=True)
# (b)
CAP = 2048; ref = L.greedy_run(E.EnginePKQ97(model, kvb={i: (4, 4) for i in att}), rt, ids, 8, CAP)
P = max(len(i) for i in ids); new = L.greedy_run(PG.EnginePG97(model, CAP, P, CAP), rt, ids, 8, CAP)
res['b'] = same(ref, new); res['b_pass'] = all(x['tokens_equal'] and x['mx_equal'] for x in res['b']); print('(b)', res['b_pass'], [x['len_a'] for x in res['b']], flush=True)
# (c)
r16 = L.greedy_run(PG.EnginePG97(model, 512, P, CAP), rt, ids, 16, CAP)
r1 = L.greedy_run(PG.EnginePG97(model, 512, P, CAP), rt, ids, 1, CAP)
res['c'] = same(r1, r16); res['c_pass'] = all(x['tokens_equal'] and x['mx_equal'] for x in res['c']); res['c_vs_kv4_first_diff'] = [same([a], [b])[0]['first_diff'] for a, b in zip(ref, r16)]
print('(c)', res['c_pass'], [x['len_a'] for x in res['c']], flush=True)
res['sec'] = time.time() - t0; json.dump(res, open(OUT + '/known97pg.json', 'w'), indent=1)
print('ALL', all(res[k] for k in res if k.endswith('_pass')))
