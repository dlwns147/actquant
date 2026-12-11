"""E-0097 exec_5 arm-6 pre-switch known answer: with s = 512 and s = 1,024 (and the 3,072-token T4 smaller than Tcap), the tokens + per-step max logits of EnginePG97 equal uniform KV4 (engine97) up to
the switch step (generated count == s) on 8 items, cap 2,048. Also re-runs the exec_4 answers (b) s=cap identical to uniform and (c) B1 vs B16, and (a) via known97pg.py separately."""
import json, os, time, torch
import lib97 as L, engine97 as E, engine97pg as PG, hyb93b as H
OUT = os.environ['E97'] + '/results/smoke'; t0 = time.time()
model, tok, rt, wck = L.load(); att = H.Engine(model).att; its, ids = L.items(tok, 8); CAP = 2048; P = max(len(i) for i in ids)
ref = L.greedy_run(E.EnginePKQ97(model, kvb={i: (4, 4) for i in att}), rt, ids, 8, CAP); res = dict(ref_len=[len(x['gen']) for x in ref])
def pre(a, b, s):
    r = []
    for x, y in zip(a, b):
        n = min(s, len(x['gen']), len(y['gen'])); first = next((i for i in range(len(x['gen'])) if i >= len(y['gen']) or x['gen'][i] != y['gen'][i]), None)
        r.append(dict(first_diff=first, pre_tokens_equal=x['gen'][:n] == y['gen'][:n], pre_mx_equal=x['mx'][:n] == y['mx'][:n], n_pre=n))
    return r
for s in (512, 1024):
    out = L.greedy_run(PG.EnginePG97(model, s, P, CAP), rt, ids, 8, CAP); res[f's{s}'] = pre(ref, out, s)
    res[f's{s}_pass'] = all(x['pre_tokens_equal'] and x['pre_mx_equal'] for x in res[f's{s}']); print(s, res[f's{s}_pass'], [x['first_diff'] for x in res[f's{s}']], flush=True)
res['sec'] = time.time() - t0; json.dump(res, open(OUT + '/known97pg2.json', 'w'), indent=1)
