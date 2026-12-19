"""E-0170 step 3 ledger: state bytes with the engine's own arrays (new_slice of the built engine): per row, all layers; E170_DM selects the codec (the arrays are the same). usage: ledger170.py plan.pt out.json"""
import os, sys, json
plan, out = sys.argv[1:3]; os.environ['E168_PLAN'] = plan; os.environ['E126_SPLAN'] = plan
import arms126; arms126.pre('xx')
import engine98y as EY
import d170; d170.install()
import engine98i as EI, hyb93b as H, gen98 as G98, lib97, packed98 as P, torch
A100 = arms126.add(); A100.ARMS['K3P'] = ('U3', None, 'S2_GGA_PW')
model, tok, rt, wck = lib97.load(); att = H.Engine(model).att; lab, pk, st, _ = G98.resolve('K3P', 'unused')
eng, ctx = EI.build(model, tok, att, lab, pk, st, graph=False)
sl = eng.state_store.new_slice()
per = {}
for j, dd in sl['S'].items():
    for k, t in dd.items(): per[k] = per.get(k, 0) + t.numel() * t.element_size()
tot = sum(per.values()); MF = P.MF
bps = eng.state_store.bytes_per_seq() if hasattr(eng.state_store, 'bytes_per_seq') else None
res = dict(bytes_per_seq_engine_fn=bps, dm=d170.DM, MF=MF, bytes_per_row_total=tot / MF, by_array_per_row={k: v / MF for k, v in per.items()}, extra_scheduler_bytes_per_row_per_layer=4, extra_layers=len(sl['S']), extra_seed_bytes_per_row=4, expected=6998368)
json.dump(res, open(out, 'w'), indent=1); print(json.dumps(res))
