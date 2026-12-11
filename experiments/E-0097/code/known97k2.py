"""E-0097 exec_6 known answer: all-2 engine97 (K2/V2, fp32 state, no PACE) tokens + per-step max logits == engine93hq kv2 (EnginePKQ bits 2, no PACE), 4 items, cap 1,024, greedy. Output results/smoke/known97k2.json."""
import json, os, torch
import lib97 as L, engine93hq as Q, engine97 as E, hyb93b as H
OUT = os.environ['E97'] + '/results/smoke'; os.makedirs(OUT, exist_ok=True)
model, tok, rt, wck = L.load(); att = H.Engine(model).att; its, ids = L.items(tok, 8)
ref = L.greedy_run(Q.EnginePKQ(model, kvb={i: 2 for i in att}), rt, ids[:4], 4, 1024)
new = L.greedy_run(E.EnginePKQ97(model, kvb={i: (2, 2) for i in att}), rt, ids[:4], 4, 1024)
r = [dict(len_ref=len(x['gen']), len_new=len(y['gen']), tokens_equal=x['gen'] == y['gen'], mx_equal=x['mx'] == y['mx']) for x, y in zip(ref, new)]
res = dict(wcheck=wck, items=r, passed=all(x['tokens_equal'] and x['mx_equal'] for x in r)); json.dump(res, open(OUT + '/known97k2.json', 'w'), indent=1); print(res)
