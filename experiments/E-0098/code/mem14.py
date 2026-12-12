"""E-0098 exec_14: per-slice GPU memory of engine98j vs the B formula's modeled bytes. usage: [E98_KVG=128] mem14.py <case U2|U3|U4> [Tmax=34304]
prints: modeled seq_bytes x MF, measured allocation of one slice (SliceI), and of a second slice."""
import os, sys
import engine98j as EJ
import engine98i as EI
import engine98f as EF
import json, torch
import hyb93b as H, lib97, packed98 as P
case = sys.argv[1]; Tmax = int(sys.argv[2]) if len(sys.argv) > 2 else 34304
model, tok, rt, wck = lib97.load(); att = H.Engine(model).att
eng, ctx = EI.build(model, tok, att, case, None, None)
torch.cuda.synchronize(); a0 = torch.cuda.memory_allocated()
sl = eng.slice_cls(eng, Tmax); torch.cuda.synchronize(); a1 = torch.cuda.memory_allocated()
sl2 = eng.slice_cls(eng, Tmax); torch.cuda.synchronize(); a2 = torch.cuda.memory_allocated()
L0 = sl.cache.layers[att[0]]
rec = dict(case=case, kvg=EJ.KVG, W=P.W, G=P.G, MF=EF.MF, Tmax=Tmax, nkv=eng.nkv, hd=eng.hd, base_gib=a0 / 2 ** 30,
           modeled_slice_gib=P.seq_bytes(eng, P.up(Tmax, 1024)) * EF.MF / 2 ** 30, slice1_gib=(a1 - a0) / 2 ** 30, slice2_gib=(a2 - a1) / 2 ** 30,
           ak_shape=list(L0.ak.shape), av_shape=list(L0.av.shape), wk_shape=list(L0.wk.shape), free_gib=torch.cuda.mem_get_info()[0] / 2 ** 30)
print('MEM14', json.dumps(rec), flush=True)
