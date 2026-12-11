"""E-0098 exec_10: profile the current packed engine (packed98) at B 200: where a decode step's time goes.
usage: prof98f.py <case A3|S2|S3|S4|U2> <out_dir> [B=200] [NTOK=48]
Times (cuda-synchronized wall) per call of: eng.step total, the model forward inside it, _pack_rows, choose (sampler) per row,
state decode / encode (S rows); plus a torch.profiler table over 2 steps of the first slice (steps 20-21)."""
import json, os, sys, time
import torch
import hyb93b as H, packed98 as P, gen98 as G98, lib97
from sampler import SEED_BASE, reference_warpers, inverse_cdf

case, out = sys.argv[1:3]; B = int(sys.argv[3]) if len(sys.argv) > 3 else 200; NTOK = int(sys.argv[4]) if len(sys.argv) > 4 else 48
os.makedirs(out, exist_ok=True); E98 = os.environ['E98']
J = f'{E98}/results/freeze_s2/rows.json,{E98}/results/freeze_s3/rows.json,{E98}/results/freeze_s4/rows.json'
ROW = dict(A3='A3', S2='S2_GGA_PW', S3='S3_GGA44', S4='S4_HybridQuant')
its = json.load(open(f'{lib97.E90}/results/items/items.json'))
model, tok, rt, wck = lib97.load(); att = H.Engine(model).att; warp = reference_warpers()
if case == 'U2': label, pick, state = 'U2', None, None
else: label, pick, state, _ = G98.resolve(ROW[case], J)
eng, ctx = P.build(model, tok, att, label, pick, state)
enc = lambda x: tok(tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids
T = {}
def tm(name, f):
    def g(*a, **kw):
        torch.cuda.synchronize(); t = time.time(); r = f(*a, **kw); torch.cuda.synchronize(); T.setdefault(name, []).append(time.time() - t); return r
    return g
eng._forward = tm('forward', eng._forward); eng._pack_rows = tm('pack_rows', eng._pack_rows)
st = eng.state_store
if st is not None: st.decode = tm('state_decode', st.decode); st.encode = tm('state_encode', st.encode)
step0 = eng.step; nstep = [0]; prof = {}
def step(sl, toks):
    nstep[0] += 1
    if nstep[0] == 20:
        prof['p'] = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]); prof['p'].__enter__()
    r = tm('step', step0)(sl, toks)
    if nstep[0] == 21:
        torch.cuda.synchronize(); prof['p'].__exit__(None, None, None)
        p = prof['p'].key_averages()
        open(f'{out}/prof_{case}_cpu.txt', 'w').write(p.table(sort_by='cpu_time_total', row_limit=45))
        open(f'{out}/prof_{case}_cuda.txt', 'w').write(p.table(sort_by='cuda_time_total', row_limit=45))
    return r
eng.step = step

def choose(lg, it, n):
    t = time.time(); s = lg.float().reshape(1, -1); lp = torch.log_softmax(s, -1); tv = torch.topk(s, 2, -1).values
    it['ent'].append(float(-(lp.exp() * lp).sum())); it['marg'].append(float(tv[0, 0] - tv[0, 1]))
    pr = torch.softmax(warp(None, s), -1); u = torch.rand(1, generator=it['gen'], dtype=torch.float64)
    j = int(inverse_cdf(pr, u)[0]); T.setdefault('choose_row', []).append(time.time() - t); return j
use = [its[i % len(its)] for i in range(B)]
items = [dict(ids=enc(x), cap=NTOK, key=n, ent=[], marg=[], gen=torch.Generator().manual_seed(SEED_BASE + int(x['idx']))) for n, x in enumerate(use)]
Tmax = 34304
t0 = time.time()
with torch.no_grad(), rt.context(), ctx(): res = eng.run(items, B, Tmax, choose)
wall = time.time() - t0
S = {k: dict(n=len(v), mean_ms=1e3 * sum(v[5:]) / max(1, len(v[5:])), total_s=sum(v)) for k, v in T.items()}
rec = dict(case=case, B=B, ntok=NTOK, calls=res['calls'], wall=wall, tok_per_s=B * NTOK / wall, timers=S, peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30,
           graph=getattr(eng, 'graph_info', None))
json.dump(rec, open(f'{out}/prof_{case}.json', 'w'), indent=1); print(json.dumps(rec), flush=True)
