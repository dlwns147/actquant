"""E-0097 exec_1 known answers (1): (a) uniform = engine93hq bitwise (kv4, kv3; 4 items cap 1,024); (b) stored codes of a mixed config == fake KIVI
at each layer's width (2 prompts); (c) mixed config B 1 vs B 16 identical tokens (8 items, cap 1,024). Greedy decode. Output: results/smoke/known97.json."""
import json, os, sys, time, hashlib, torch
import lib97 as L, engine93hq as Q, engine97 as E, hyb93b as H, hyb93hp as HP
OUT = os.environ['E97'] + '/results/smoke'; os.makedirs(OUT, exist_ok=True)
t0 = time.time(); model, tok, rt, wck = L.load(); att = H.Engine(model).att; print('att layers', att, 'wcheck', wck, flush=True)
its, ids = L.items(tok, 8); CAP = 1024; res = dict(wcheck=wck, att=att)
KS = [4, 2, 3, 4, 2, 3, 4, 2]; VS = KS[::-1]; MIX = E.mixed(att, KS, VS); res['mixed'] = dict(K=KS, V=VS)
def same(a, b):
    r = []
    for x, y in zip(a, b):
        n = min(len(x['gen']), len(y['gen'])); first = next((i for i in range(n) if x['gen'][i] != y['gen'][i]), None)
        r.append(dict(len_a=len(x['gen']), len_b=len(y['gen']), tokens_equal=x['gen'] == y['gen'], first_diff=first, mx_equal=x['mx'] == y['mx'],
                      max_abs_mx=max((abs(p - q) for p, q in zip(x['mx'], y['mx'])), default=0.0)))
    return r
# (a)
for b in (4, 3):
    ref = L.greedy_run(Q.EnginePKQ(model, kvb={i: b for i in att}), rt, ids[:4], 4, CAP)
    new = L.greedy_run(E.EnginePKQ97(model, kvb={i: (b, b) for i in att}), rt, ids[:4], 4, CAP)
    res[f'a_kv{b}'] = same(ref, new); res[f'a_kv{b}_pass'] = all(x['tokens_equal'] and x['mx_equal'] for x in res[f'a_kv{b}'])
    print(f'(a) kv{b}', res[f'a_kv{b}_pass'], [x['len_a'] for x in res[f'a_kv{b}']], flush=True)
# (b): record the inputs of every _put, compare stored codes (dequantized) with fake KIVI at the layer's widths
from e61 import fq_masked, fq_asym
rec = {}; orig = E.PKLayer97._put
def spy(self, rows, K, V, o, e):
    r = rows.start // self.nkv; rec.setdefault((id(self), r), dict(layer=self, K=[], V=[], o=[]))
    d = rec[(id(self), r)]; d['K'].append(K.detach().clone()); d['V'].append(V.detach().clone()); d['o'].append((o, e)); return orig(self, rows, K, V, o, e)
E.PKLayer97._put = spy
eng = E.EnginePKQ97(model, kvb=MIX); outb = L.greedy_run(eng, rt, ids[:2], 2, 200)   # 2 prompts, 200 decode steps -> the ring pack path too
E.PKLayer97._put = orig
sl = eng._slices[0]; rowsb = []
# the slice was torn down when the item finished (rows zeroed only on join), so the buffers still hold the last codes of each row
for (lid, r), d in rec.items():
    Ly = d['layer']; K = torch.cat(d['K'], 1); V = torch.cat(d['V'], 1); n = K.shape[1]; assert d['o'][0][0] == 0 and d['o'][-1][1] == n
    Kd, Vd = Ly.deq_row(r, n)
    Kf = fq_masked(K[None], Ly.bk, 32, -2, None)[0]; Vf = fq_asym(V[None], Ly.bv, 32, -1)[0]
    rowsb.append(dict(layer=[i for i in att if sl.cache.layers[i] is Ly][0], row=r, bk=Ly.bk, bv=Ly.bv, ntok=n,
                      k_diff=int((Kd.view(torch.int16) != Kf.view(torch.int16)).sum()), v_diff=int((Vd.view(torch.int16) != Vf.view(torch.int16)).sum())))
res['b_rows'] = rowsb; res['b_pass'] = all(x['k_diff'] == 0 and x['v_diff'] == 0 for x in rowsb) and len(rowsb) == 2 * len(att)
print('(b)', res['b_pass'], flush=True)
# (c)
r1 = L.greedy_run(E.EnginePKQ97(model, kvb=MIX), rt, ids, 1, CAP)
r16 = L.greedy_run(E.EnginePKQ97(model, kvb=MIX), rt, ids, 16, CAP)
res['c'] = same(r1, r16); res['c_pass'] = all(x['tokens_equal'] and x['mx_equal'] for x in res['c']); print('(c)', res['c_pass'], [x['len_a'] for x in res['c']], flush=True)
res['sec'] = time.time() - t0
json.dump(res, open(OUT + '/known97.json', 'w'), indent=1)
print('ALL', all(res[k] for k in res if k.endswith('_pass')))
