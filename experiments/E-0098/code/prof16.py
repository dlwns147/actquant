"""E-0098 exec_16 speed probe (= prof13 on engine98j / engine98t; Tmax = L0 + caps (env E16_TMAX overrides), so MF 512 fits;
E16_ENG=t imports engine98t). Was: E-0098 exec_13 speed probe: decode step time per row-count tier, at a given context length.
usage: prof13.py <ref|new> <case> <out_dir> <L0> [P=24]
  B = MF items, prompts padded to L0 tokens (the item's chat prompt preceded by the text of other E-0090 problems, tokenized; synthetic
  context, real tokens), no stop token, caps staggered so the live rows go MF, MF/2, ..., 8, 8 in phases of P steps
  (engine98i moves them down to the matching tier; engine98g keeps running MF rows).
  Records per decode step: tier m, live rows, GPU step ms (synchronized), and the host time between steps (sampler + bookkeeping).
  -> <out>/prof_<eng>_<case>_MF<MF>_L<L0>.json  (per tier: median step ms, median host ms, tok/s of the live rows)
cases: as acc13 (U2 U3 U4 A3 S2 S3 Sb)."""
import os, sys
eng_kind, case, out, L0 = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]); PH = int(sys.argv[5]) if len(sys.argv) > 5 else 24
import engine98j as EJ
if os.environ.get('E16_ENG') == 't':
    import engine98t as ET
import engine98i as EI; BUILD = EI.build
import engine98f as EF
mode_ref = False
import json, time
import torch
import hyb93b as H, gen98 as G98, lib97
from sampler import SEED_BASE

os.makedirs(out, exist_ok=True); E98 = os.environ['E98']; MF = EF.MF
J = f'{E98}/results/freeze_s2/rows.json,{E98}/results/freeze_s3/rows.json,{E98}/results/freeze_s4/rows.json'
ROW = dict(A3='A3', S2='S2_GGA_PW', S3='S3_GGA44')
model, tok, rt, wck = lib97.load(); att = H.Engine(model).att
if case.startswith('U'): lab, pk, st = case, None, None
elif case == 'Sb': lab, pk, st = 'U4', None, 'BF16'
else: lab, pk, st, _ = G98.resolve(ROW[case], J)
eng, ctx = BUILD(model, tok, att, lab, pk, st, graph=os.environ.get('E13_PROF') != '1')
PROF = os.environ.get('E13_PROF') == '1'; PDONE = set()
its = json.load(open(f'{lib97.E90}/results/items/items.json'))
enc = lambda x: tok(tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids
pad = tok('\n\n'.join(x['user'] for x in its[200:] + its[:200]), add_special_tokens=False).input_ids
caps = []; n = MF; k = 1
while n > 8: caps += [k * PH] * (n // 2); n //= 2; k += 1
caps += [k * PH] * (MF - len(caps) - 8) + [(k + 1) * PH] * 8
items = []
for j, (x, cap) in enumerate(zip([its[i % len(its)] for i in range(MF)], caps)):   # exec_16: cycle the 200 items to MF rows
    ids = enc(x); need = max(0, L0 - len(ids)); o = (j * 997) % max(1, len(pad) - need)
    items.append(dict(ids=pad[o:o + need] + ids, cap=cap, key=str(x['idx']), ent=[], marg=[], lp=[], gen=torch.Generator().manual_seed(SEED_BASE + int(x['idx']))))
smp = (EF.Sampler if mode_ref else EI.Sampler)('prod'); SMP = {}; REC = []; last = [None]; pre = []


def choose(lg, rows):
    t = time.time()
    if lg.shape[0] == 1: pre.append(t)
    r = smp(lg, rows); last[0] = time.time()
    if lg.shape[0] > 1: SMP.setdefault(lg.shape[0], []).append(1e3 * (last[0] - t))
    return r


s0 = eng.step
def step(*a):
    t = time.time(); host = (t - last[0]) if last[0] else None
    m = a[2] if len(a) > 2 else MF
    if PROF and m not in PDONE and sum(1 for x in REC if x[0] == m) >= 3:          # graph off: CUDA op table of 2 steps at this tier
        PDONE.add(m)
        from torch.profiler import profile, ProfilerActivity
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as pf:
            r = s0(*a); a2 = (a[0], a[1]) + tuple(a[2:]); torch.cuda.synchronize()
        open(f'{out}/op_{eng_kind}_{case}_m{m}.txt', 'w').write(pf.key_averages().table(sort_by='cuda_time_total', row_limit=60))
        return r
    torch.cuda.synchronize(); t1 = time.time(); r = s0(*a); torch.cuda.synchronize(); t2 = time.time(); live = sum(1 for it in a[0].items if it is not None)
    REC.append((m, live, 1e3 * (t2 - t1), None if host is None else 1e3 * host)); return r
eng.step = step
Tmax = int(os.environ.get('E16_TMAX', '0')) or ((L0 + max(caps) + 16 + 1023) // 1024) * 1024
torch.cuda.synchronize(); t0 = time.time()
with torch.no_grad(), rt.context(), ctx(): res = eng.run(items, MF, Tmax, choose)
wall = time.time() - t0
by = {}
for i, (m, live, ms, host) in enumerate(REC):
    if i < 3: continue
    by.setdefault(live, dict(m=m, ms=[], host=[]))['ms'].append(ms)
    if host is not None: by[live]['host'].append(host)
med = lambda v: sorted(v)[len(v) // 2] if v else None
tab = {live: dict(m=d['m'], n=len(d['ms']), step_ms=med(d['ms'][2:] or d['ms']), host_ms=med(d['host'][2:] or d['host']),
                  tok_per_s=live / ((med(d['ms'][2:] or d['ms']) + (med(d['host']) or 0)) / 1e3)) for live, d in sorted(by.items(), reverse=True)}
rec = dict(engine=eng_kind, case=case, kv=lab, state=str(st), MF=MF, L0=L0, phase=PH, Tmax=Tmax, wall=wall, prefill_s=(pre[-1] - t0) if pre else None, calls=res['calls'],
           graph=dict(eng.graph_info), conf=getattr(eng, 'e98i', None), gpu=torch.cuda.get_device_name(), peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30,
           gdn_stats=(dict(EI.GDN_STATS) if not mode_ref else None), tiers=tab, sampler_ms={m: med(v) for m, v in SMP.items()}, raw=REC)
json.dump(rec, open(f'{out}/prof_{eng_kind}_{case}_MF{MF}_L{L0}.json', 'w'), default=str)
print(json.dumps({k: v for k, v in rec.items() if k != 'raw'}, default=str), flush=True)
