"""E-0098 exec_15 acceptance (D-081 b + batch composition) = acc13 with ref = engine98j (process with E98K=0) and new = engine98k (E98K=1),
both built by engine98k.build (EI.build) with engine98i's sampler; cases = E-0100 arms (arms100: R K K2 S S5 Sb K2S5 ...); Tmax 4096 for every
run (ref and new; exec_14: two 34,304-token U4 slices in one process OOM); gc between the B8 and mix runs.
Was: exec_13 acceptance: teacher-forced logits of engine98i vs engine98g on the same inputs.
usage: acc13.py ref <case> <out_dir> [NTOK=1024]   engine98g (E93_MF 128), 8 items (E-0090 items 0-7), B 8, production sampler
                                                  and seeds; per step and item records the top-32 logit ids / values, the logits at
                                                  512 fixed vocabulary ids, the drawn token -> <out>/ref_<case>.pt
       acc13.py new <case> <out_dir> [NTOK]       engine98i; the same 8 items FORCED to the ref tokens, in two batches:
                                                  'B8'  = the 8 items alone (tier 8 the whole run),
                                                  'mix' = 120 fillers (E-0090 items 8-127, cap 256, sampled) in slots 0-119 + the 8
                                                          items in slots 120-127 (tier 128, then the move to tier 8);
                                                  at every step the logits at the ref's ids (top-32 + 512 fixed) are compared.
                                                  -> <out>/new_<case>.json (+ new_<case>.pt with the gathered values)
cases: U2 U3 U4 (KV only), A3, S2 (S2_GGA_PW pick), S3 (S3_GGA44 pick), Sb (U4 + bf16 state)."""
import os, sys
mode, case, out = sys.argv[1:4]; NTOK = int(sys.argv[4]) if len(sys.argv) > 4 else 1024
import engine98k as EK                       # first (E98K from the environment: 0 for ref, 1 for new)
assert EK.ON == (mode == 'new'), (EK.ON, mode)
import engine98i as EI; BUILD = EI.build; CONF = None
import gc
import engine98f as EF
mode_ref = mode == 'ref'
import json, time
import torch
import hyb93b as H, gen98 as G98, lib97, mathscore as M
from sampler import SEED_BASE

os.makedirs(out, exist_ok=True); E98 = os.environ['E98']; MF = EF.MF
sys.path.insert(0, os.environ.get('E100C', '/SSD/actquant_rloop/work/rloop/experiments/E-0100/code'))
import arms100                               # noqa: F401  (patches gen98.resolve)
TMAX = int(os.environ.get('E15_TMAX', '4096'))
NTOP, NFIX = 32, 512
model, tok, rt, wck = lib97.load(); att = H.Engine(model).att
lab, pk, st, _ = G98.resolve(case, 'unused')
t0 = time.time(); eng, ctx = BUILD(model, tok, att, lab, pk, st, graph=True); tbuild = time.time() - t0
if CONF is None: CONF = dict(engine='engine98k' if EK.ON else 'engine98j', **{k: (v if not isinstance(v, dict) else dict(v)) for k, v in eng.e98i.items()})
its = json.load(open(f'{lib97.E90}/results/items/items.json'))
enc = lambda x: tok(tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids
mk = lambda x, cap: dict(ids=enc(x), cap=cap, key=str(x['idx']), stops=(M.IM_END,), ent=[], marg=[], lp=[], top=[], gen=torch.Generator().manual_seed(SEED_BASE + int(x['idx'])))
TEST = [str(x['idx']) for x in its[:8]]
smp = EI.Sampler('prod')
FIX = None
T = []


def timed(eng):
    s0 = eng.step
    def f(*a, **kw):
        torch.cuda.synchronize(); t = time.time(); r = s0(*a, **kw); torch.cuda.synchronize(); T.append((a[2] if len(a) > 2 else MF, time.time() - t)); return r
    eng.step = f


timed(eng)


def run(items, B):
    gc.collect(); torch.cuda.empty_cache()
    if eng.state_store is not None and hasattr(eng.state_store, 'slices'): eng.state_store.slices = []
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t = time.time(); del T[:]
    with torch.no_grad(), rt.context(), ctx(): r = eng.run(items, B, TMAX, choose)
    sec = time.time() - t; ms = {}
    for m, x in T[5:]: ms.setdefault(m, []).append(x)
    return dict(sec=sec, calls=r['calls'], tiers=r.get('tiers'), moves=r['moves'], peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30,
                step_ms={m: 1e3 * sorted(v)[len(v) // 2] for m, v in ms.items()}, graph=dict(eng.graph_info))


if mode == 'ref':
    sig = {k: dict(ti=[], tv=[], fv=[], gen=[]) for k in TEST}

    def choose(lg, rows):
        global FIX
        if FIX is None: FIX = torch.randperm(lg.shape[1], generator=torch.Generator().manual_seed(0))[:NFIX].to(lg.device)
        tv, ti = torch.topk(lg, NTOP, -1); fv = lg[:, FIX]; tv, ti, fv = tv.cpu(), ti.cpu(), fv.cpu()
        tk = smp(lg, rows)
        for r, x in enumerate(rows):
            if x is None or x[0]['key'] not in sig: continue
            d = sig[x[0]['key']]; d['ti'].append(ti[r]); d['tv'].append(tv[r]); d['fv'].append(fv[r]); d['gen'].append(tk[r])
        return tk
    info = run([mk(x, NTOK) for x in its[:8]], 8)
    torch.save(dict(sig={k: dict(ti=torch.stack(v['ti']), tv=torch.stack(v['tv']), fv=torch.stack(v['fv']), gen=v['gen']) for k, v in sig.items()},
                    fix=FIX.cpu(), conf=CONF, run=info, case=case, ntok=NTOK, kv=lab, state=str(st)), f'{out}/ref_{case}.pt')
    print(json.dumps(dict(case=case, mode=mode, tbuild=tbuild, **info, lens={k: len(v['gen']) for k, v in sig.items()})), flush=True)
    sys.exit(0)

# ---------------------------------------------------------------- new: forced to the ref tokens
R = torch.load(f'{out}/ref_{case}.pt'); FIX = R['fix']; S = R['sig']
for k in TEST: S[k]['ids'] = torch.cat([S[k]['ti'], FIX[None].expand(S[k]['ti'].shape[0], -1)], 1); S[k]['vals'] = torch.cat([S[k]['tv'], S[k]['fv']], 1)
GOT = {}


def choose(lg, rows):
    tk = smp(lg, rows)
    for r, x in enumerate(rows):
        if x is None: continue
        it, n = x; k = it['key']
        if k not in S or not it.get('_test'): continue
        d = S[k]
        if n >= len(d['gen']): continue
        g = lg[r, d['ids'][n].to(lg.device)].float().cpu(); top1 = int(lg[r].argmax())
        GOT[cur][k].append((g, top1)); tk[r] = d['gen'][n]
    return tk


res = dict(case=case, conf=CONF, ntok=NTOK, kv=lab, state=str(st), wcheck=wck, tbuild=tbuild, attn=model.config.get_text_config()._attn_implementation,
           gpu=torch.cuda.get_device_name(), runs={})
keep = {}
for cur, items, B in (('B8', [dict(mk(x, NTOK), _test=True) for x in its[:8]], 8),
                      ('mix', [mk(x, 256) for x in its[8:8 + MF - 8]] + [dict(mk(x, NTOK), _test=True) for x in its[:8]], MF)):
    GOT[cur] = {k: [] for k in TEST}
    info = run(items, B)
    per = {}; allg = {}
    for k in TEST:
        d = S[k]; n = len(GOT[cur][k])
        if not n: per[k] = dict(n=0); continue
        g = torch.stack([a for a, _ in GOT[cur][k]]); rv = d['vals'][:n].float(); dd = (g - rv).abs()
        t1 = torch.tensor([b for _, b in GOT[cur][k]]); r1 = d['ti'][:n, 0]
        agree = (t1 == r1); marg = (d['tv'][:n, 0] - d['tv'][:n, 1]).float()
        dis = (~agree).nonzero().flatten().tolist()
        per[k] = dict(n=n, ref_n=len(d['gen']), top1_agree=float(agree.float().mean()), n_disagree=len(dis), first_disagree=dis[0] if dis else None,
                      ref_margin_at_disagree=[round(float(marg[i]), 4) for i in dis[:20]], max_abs=float(dd.max()), mean_abs=float(dd.mean()),
                      p99_abs=float(dd.flatten().kthvalue(max(1, int(0.99 * dd.numel()))).values), max_abs_top1=float(dd[:, 0].max()), mean_abs_top1=float(dd[:, 0].mean()))
        allg[k] = g
    keep[cur] = allg
    tot = sum(p.get('n', 0) for p in per.values())
    agg = dict(steps=tot, top1_agree=sum(p['top1_agree'] * p['n'] for p in per.values() if p.get('n')) / max(1, tot),
               max_abs=max(p.get('max_abs', 0) for p in per.values()), mean_abs=sum(p['mean_abs'] * p['n'] for p in per.values() if p.get('n')) / max(1, tot))
    res['runs'][cur] = dict(info=info, agg=agg, items=per)
    print(json.dumps(dict(case=case, run=cur, agg=agg, sec=info['sec'], tiers=info['tiers'], step_ms=info['step_ms'], moves=info['moves'], graph=info['graph'])), flush=True)
# batch composition: B8 vs mix (both engine98i), same forced inputs
bc = {}
for k in TEST:
    a, b = keep['B8'].get(k), keep['mix'].get(k)
    if a is None or b is None: continue
    n = min(len(a), len(b)); dd = (a[:n] - b[:n]).abs()
    bc[k] = dict(n=n, max_abs=float(dd.max()), mean_abs=float(dd.mean()), bitwise=bool(torch.equal(a[:n], b[:n])))
res['B8_vs_mix'] = bc
try:
    res['gdn98f_stats'] = dict(EI.GDN_STATS); res['e98k_stats'] = dict(EK.STATS)
except Exception: pass
json.dump(res, open(f'{out}/new_{case}.json', 'w'), indent=1)
print(json.dumps(dict(case=case, B8_vs_mix=bc)), flush=True)
