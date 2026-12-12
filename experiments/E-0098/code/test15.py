"""E-0098 exec_15 tests of engine98k's fused state step (gdn98k) in the model. usage: test15.py <test> <arm> <out_dir> [NTOK=512] [NIT=4]
arms: E-0100 arms100 (S5 = U4 + S2_GGA_PW, S = U4 + S3_GGA44, Sb = U4 + BF16, K2S5 = U2 + S2_GGA_PW, ...).
tests (graph off, they sync):
  known  NIT items (E-0090 items 0..), B = NIT (tier 8), NTOK tokens, check=True: at every decode call and GDN layer the stored codes
         (decoded) == statecodecs.fit_codes(the kernel's own pre-encode state) (pivot heads: fp16 of the kernel's S_out); PW queue ==
         statequant fp8_vec of the kernel's own A p_j / beta k and of v; shifted entries == the old ones. Prefill join: state98f's.
  cmp    (run with E98K_CMP=1) same items: at every decode call engine98j's path runs on a clone of the store, then the fused one;
         output o, new stored state and queue compared (engine98k.CMP). Tokens follow the fused path.
-> <out>/<test>_<arm>.json"""
import engine98k as EK                       # first
import engine98i as EI
import engine98f as EF
import json, os, sys, time
import torch
sys.path.insert(0, os.environ.get('E100C', '/SSD/actquant_rloop/work/rloop/experiments/E-0100/code'))
import arms100                               # noqa: F401  (patches gen98.resolve)
import hyb93b as H, gen98 as G98, lib97, mathscore as M
from sampler import SEED_BASE

test, arm, out = sys.argv[1:4]; NTOK = int(sys.argv[4]) if len(sys.argv) > 4 else 512; NIT = int(sys.argv[5]) if len(sys.argv) > 5 else 4
os.makedirs(out, exist_ok=True)
model, tok, rt, wck = lib97.load(); att = H.Engine(model).att
lab, pk, st, _ = G98.resolve(arm, 'unused')
eng, ctx = EI.build(model, tok, att, lab, pk, st, graph=False, check=(test == 'known'))
its = json.load(open(f'{lib97.E90}/results/items/items.json'))
enc = lambda x: tok(tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids
items = [dict(ids=enc(x), cap=NTOK, key=str(x['idx']), stops=(M.IM_END,), ent=[], marg=[], lp=[], gen=torch.Generator().manual_seed(SEED_BASE + int(x['idx']))) for x in its[:NIT]]
smp = EI.Sampler('prod')
torch.cuda.synchronize(); t = time.time()
with torch.no_grad(), rt.context(), ctx(): r = eng.run(items, NIT, 4096, smp)
sec = time.time() - t
s = eng.state_store
res = dict(test=test, arm=arm, kv=lab, state=str(st), ntok=NTOK, nit=NIT, sec=sec, calls=r['calls'], tiers=r.get('tiers'), e98=eng.e98i.get('e98k'),
           gpu=torch.cuda.get_device_name(), stats=dict(EK.STATS), lens=[len(i['_gen']) for i in items],
           mism=dict(getattr(s, 'mism', {}) or {}), cmp={k: v for k, v in EK.CMP.items()} if test in ('cmp', 'ab') else None,
           texts=[tok.decode(i['_gen'][:120]) for i in items[:2]])
json.dump(res, open(f'{out}/{test}_{arm}.json', 'w'), indent=1, default=str)
print(json.dumps({k: v for k, v in res.items() if k not in ('texts',)}, default=str)[:3000], flush=True)
ok = True
if test == 'known':
    m = res['mism']; ok = EK.STATS['fused'] > 0 and m.get('join', 0) == 0
if test == 'cmp': ok = EK.STATS['fused'] > 0 and (EK.CMP['calls'] > 0 or 'ab' in EK.CMP)
sys.exit(0 if ok else 1)
