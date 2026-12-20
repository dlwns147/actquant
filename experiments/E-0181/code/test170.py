"""E-0170 = test169.py + d170 (E170_DM, E170_TEST=1 -> dither-aware oracle d170.ORD, state hash).
E-0168 p2 codec oracle IN THE ENGINE'S OWN BATCHED PATH (test126.py with our arm / items): check=True, graph off, NIT non-verdict items run together as one batch for NTOK tokens
(prompt end -> first decode steps -> queue fill 0..8 -> rollovers); per GDN call the kernel's own O' tile (X) is fitted by the reference fit (E168_REFFIT) and compared with the decoded stored state (ORC q_values / q_differ per call).
usage: test168.py <plan.pt> <items.json> <out.json> [NTOK=256] [NIT=8]; env as serve168.sh (E168_PLAN, E126_S=1, E126_AUTO, E168_QUOT, E163_RC0, E168_REFFIT)"""
import os, sys
plan, itf, out = sys.argv[1:4]; NTOK = int(sys.argv[4]) if len(sys.argv) > 4 else 256; NIT = int(sys.argv[5]) if len(sys.argv) > 5 else 8
arm = 'K3P'; os.environ['E168_PLAN'] = plan; os.environ['E126_SPLAN'] = plan
import arms126; arms126.pre('xx')
import engine98y as EY                       # first
import d170; d170.install()
import hashlib
HS = hashlib.sha256(); HC = [0]; GSM = EY.GS; _gs = GSM.step
def _hstep(qc, kc, vc, gc, bc, o, L, d, *a, **k):
    """bit-identity hash: o, codes, aux, queue arrays of the first E170_HASHROWS rows after every GDN call"""
    r = _gs(qc, kc, vc, gc, bc, o, L, d, *a, **k); torch.cuda.synchronize(); HC[0] += 1
    n8 = int(os.environ.get('E170_HASHROWS', '8')); MFr = d['codes'].shape[0]
    for t in [o] + [d[nm] for nm in ('codes', 'aux', 'qp', 'qps', 'qv', 'qvs')]:
        HS.update(t.reshape(MFr, -1)[:n8].contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return r
GSM.step = _hstep
import engine98k as EK
import engine98i as EI
import json, time
import torch
A100 = arms126.add(); A100.ARMS['K3P'] = ('U3', None, 'S2_GGA_PW')
import chunk169; chunk169.CK['on'] = int(os.environ.get('E169_CHUNK', '0'))
import hyb93b as H, gen98 as G98, lib97, mathscore as M
from sampler import SEED_BASE
model, tok, rt, wck = lib97.load(); att = H.Engine(model).att
lab, pk, st, _ = G98.resolve(arm, 'unused')
eng, ctx = EI.build(model, tok, att, lab, pk, st, graph=False, check=True)
its = json.load(open(itf))[:NIT]
enc = lambda x: tok(tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids
CAPS = [int(c) for c in os.environ.get('E170_CAPS', '').split(',') if c]; BR = int(os.environ.get('E170_B', '0')) or NIT
items = [dict(ids=enc(x), cap=(CAPS[i % len(CAPS)] if CAPS else NTOK), key=str(x['idx']), stops=(M.IM_END,), ent=[], marg=[], lp=[], gen=torch.Generator().manual_seed(168000 + int(x['idx']))) for i, x in enumerate(its)]
smp = EI.Sampler('prod')
torch.cuda.synchronize(); t = time.time()
with torch.no_grad(), rt.context(), ctx(): r = eng.run(items, BR, 4096 + 2048, smp)
res = dict(plan=plan, kv=lab, ntok=NTOK, nit=NIT, ids=[x.get('id', x.get('idx')) for x in its], prompt_lens=[len(i['ids']) for i in items], sec=time.time() - t, calls=r['calls'], info=EY.INFO, stats=dict(EY.STATS), orc=EY.ORC,
           lens=[len(i['_gen']) for i in items], gpu=torch.cuda.get_device_name(), env={k: os.environ.get(k) for k in ('E168_QUOT', 'E163_RC0', 'E168_REFFIT')})
res['d170'] = dict(dm=d170.DM, ord=d170.ORD, hash=HS.hexdigest(), hash_calls=HC[0])
json.dump(res, open(out, 'w'), indent=1, default=str); print(json.dumps(res, default=str)[:3000], flush=True)
sys.exit(0 if EY.STATS['y'] > 0 else 1)
