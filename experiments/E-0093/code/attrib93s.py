"""E-0093 step 9 attribution of the engine93s vs engine93x logit gap (mixA, B = 1, one 300-token random prompt, 96 decode steps forced
to engine93x's greedy tokens). Arms: x = engine93x packed; so = engine93s with engine93x's kernel (graphs); sn = engine93s new kernel
(graphs); sn0 = new kernel without graphs. Per step: bitwise equal? max |logit diff|.   python attrib93s.py --out <json>"""
import argparse, json, os, sys
sys.path.insert(0, os.getcwd())
import torch
import engine85 as E85, engine93x as X, engine93s as S
from accept93x_cfgs import CFGS
ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--n', type=int, default=96); a = ap.parse_args()
ev, cfg = E85.build_ev(); model = ev.sample(E85.arch_of('w4kv4', cfg['linear'])); ev.awq_tm.master = None; ev.awq_tm = None; torch.cuda.empty_cache()
X.set_kv_bits(model, *CFGS['mixA'])
ids = torch.randint(1000, 150000, (300,), generator=torch.Generator().manual_seed(93)).tolist()
def go(eng, force=None):
    rows = []; got = {}; eng.on_step = lambda act, lg, prefill=False: rows.append(lg[0].float().clone())
    it = dict(ids=ids, idx=0, cap=a.n); 
    if force: it['force'] = force
    eng.alloc(1, 300 + a.n + 16); eng.run([it], a.n, greedy=True, seed=93, on_done=lambda i, r: got.update(r), stops=(), log=lambda m: None); eng.free()
    return got['gen_ids'], rows
gx, rx = go(X.Engine(model, mode='packed'))
res = {}
for name, mk in (('so', lambda: (lambda e: (setattr(e, 'oldk', True), e)[1])(S.Engine(model))), ('sn', lambda: S.Engine(model)), ('sn0', lambda: S.Engine(model, graphs=False))):
    _, r = go(mk(), force=gx)
    res[name] = dict(bitwise_steps=sum(torch.equal(u, v) for u, v in zip(r, rx)), n=len(r), max_abs=[round(float((u - v).abs().max()), 4) for u, v in zip(r, rx)][:12],
                     argmax_agree=sum(int(u.argmax()) == int(v.argmax()) for u, v in zip(r, rx)) / len(r))
    if name == 'sn': rsn = r
    if name == 'sn0': res['sn0_vs_sn_bitwise_steps'] = sum(torch.equal(u, v) for u, v in zip(r, rsn))
    print(name, res[name], flush=True)
json.dump(res, open(a.out, 'w'), indent=1); print(json.dumps(res))
