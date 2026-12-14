"""E-0126 codec oracle on engine98y (= E-0098 test15 'known' through engine98y). usage: test126.py <arm> <out_dir> [NTOK=256] [NIT=2]
check=True, graph off, NIT items (E-0090 items 0..), NTOK tokens: per GDN call (a) plans without width 32: bitwise vs engine98x cls1 on a clone
(YCMP), (b) codes oracle of the kernel's own O' + fp32-head reference (ORC). -> <out>/known_<arm>.json"""
import os, sys
arm, out = sys.argv[1], sys.argv[2]; NTOK = int(sys.argv[3]) if len(sys.argv) > 3 else 256; NIT = int(sys.argv[4]) if len(sys.argv) > 4 else 2
import arms126; arms126.pre(arm)
import engine98y as EY                       # first
import engine98k as EK
import engine98i as EI
import json, time
import torch
arms126.add()
import hyb93b as H, gen98 as G98, lib97, mathscore as M
from sampler import SEED_BASE
os.makedirs(out, exist_ok=True)
model, tok, rt, wck = lib97.load(); att = H.Engine(model).att
lab, pk, st, _ = G98.resolve(arm, 'unused')
eng, ctx = EI.build(model, tok, att, lab, pk, st, graph=False, check=True)
its = json.load(open(f'{lib97.E90}/results/items/items.json'))
enc = lambda x: tok(tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids
items = [dict(ids=enc(x), cap=NTOK, key=str(x['idx']), stops=(M.IM_END,), ent=[], marg=[], lp=[], gen=torch.Generator().manual_seed(SEED_BASE + int(x['idx']))) for x in its[:NIT]]
smp = EI.Sampler('prod')
torch.cuda.synchronize(); t = time.time()
with torch.no_grad(), rt.context(), ctx(): r = eng.run(items, NIT, 4096, smp)
s = eng.state_store
res = dict(arm=arm, kv=lab, state=str(st), ntok=NTOK, nit=NIT, sec=time.time() - t, calls=r['calls'], info=EY.INFO, stats=dict(EY.STATS), kstats=dict(EK.STATS),
           ycmp=EY.YCMP, orc=EY.ORC, mism=dict(getattr(s, 'mism', {}) or {}), lens=[len(i['_gen']) for i in items], gpu=torch.cuda.get_device_name(),
           texts=[tok.decode(i['_gen'][:200]) for i in items[:2]])
json.dump(res, open(f'{out}/known_{arm}.json', 'w'), indent=1, default=str)
print(json.dumps({k: v for k, v in res.items() if k != 'texts'}, default=str)[:4000], flush=True)
print('TEXT0', res['texts'][0][:300].replace('\n', ' '), flush=True)
sys.exit(0 if EY.STATS['y'] > 0 else 1)
