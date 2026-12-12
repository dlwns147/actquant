"""E-0098 exec_12: (1) W4 unit test of w4c12 on the model's real W4 linears; (2) decode-step profile of engine98g at 128 and 8 live rows.
usage: prof12.py unit <out>
       prof12.py prof <out> <cases comma: A3,U2,S2> [NTOK=48] [Bs=128,8]
unit: per W4 linear, x ~ N(0,1) bf16 [MF, K] (seed 0): EF.w4mm (engine98g) vs w4c12.w4c with cache 'dense' and 'tri' (values differing),
      lin.dense() vs the kernel formula (values differing); row-count invariance (rows of M = 16 / 32 / 64 vs the same rows at MF) for the
      current kernel and w4c; per shape: kernel ms at M 16 / 32 / 64 / 128 (current, w4c, F.linear on the cached weight); cache bytes.
prof: per case and B (live rows; MF fixed): engine98g graph ON, eng.step wall per step (cuda-synced), with W4C off and on (generated tokens
      compared item by item = in-model identity), then a torch.profiler table (graph OFF, 2 steps) per B with W4C off."""
import engine98h as EH                     # first (sets MF via engine98f)
import engine98f as EF
import w4c12 as WC
import json, os, sys, time
import torch
import torch.nn.functional as F
import hyb93b as H, engine93hq as Q, gen98 as G98, lib97
from sampler import SEED_BASE

mode, out = sys.argv[1:3]; os.makedirs(out, exist_ok=True); MF = EF.MF; E98 = os.environ['E98']
LOG = open(f'{out}/{mode}.log', 'a')
def say(*a):
    m = ' '.join(str(x) for x in a); print(m, flush=True); LOG.write(m + '\n'); LOG.flush()


def tm_(f, n=30):
    f(); torch.cuda.synchronize(); e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True); e0.record()
    for _ in range(n): f()
    e1.record(); torch.cuda.synchronize(); return e0.elapsed_time(e1) / n


model, tok, rt, wck = lib97.load(); att = H.Engine(model).att
say('loaded', json.dumps(dict(wcheck=wck, MF=MF, cfg=EH.CONFIG, attn=model.config.get_text_config()._attn_implementation, gpu=torch.cuda.get_device_name())))

if mode == 'unit':
    lins = [(n, m) for n, m in model.named_modules() if isinstance(m, Q.W4Linear)]
    torch.manual_seed(0); dev = next(model.parameters()).device
    res = dict(n_linears=len(lins), per_linear=[], shapes={}, MF=MF)
    tot = dict(values=0, w4c_dense_differ=0, w4c_tri_differ=0, dense_vs_tri_differ=0, rowinv_cur_differ=0, rowinv_w4c_differ=0, cache_bytes=0)
    seen = {}
    with torch.no_grad():
        for n, lin in lins:
            N, K = lin.out_features, lin.in_features
            x = torch.randn(MF, K, device=dev).to(torch.bfloat16)
            ref = EF.w4mm(x, lin)
            WC.SRC['mode'] = 'tri'; lin._wd = None; c_tri = WC.w4c(x, lin); wtri = lin._wd
            WC.SRC['mode'] = 'dense'; lin._wd = None; c_den = WC.w4c(x, lin); wden = lin._wd
            r = dict(name=n, N=N, K=K, w4c_dense_differ=int((c_den.view(torch.int16) != ref.view(torch.int16)).sum()),
                     w4c_tri_differ=int((c_tri.view(torch.int16) != ref.view(torch.int16)).sum()),
                     dense_vs_tri_differ=int((wden.view(torch.int16) != wtri.view(torch.int16)).sum()))
            inv_c = inv_w = 0
            for m in (16, 32, 64):
                if m >= MF: continue
                inv_c += int((WC.w4m(x[:m].contiguous(), lin).view(torch.int16) != ref[:m].view(torch.int16)).sum())
                inv_w += int((WC.w4c(x[:m].contiguous(), lin).view(torch.int16) != ref[:m].view(torch.int16)).sum())
            r['rowinv_cur_differ'] = inv_c; r['rowinv_w4c_differ'] = inv_w
            for k in ('w4c_dense_differ', 'w4c_tri_differ', 'dense_vs_tri_differ', 'rowinv_cur_differ', 'rowinv_w4c_differ'): tot[k] += r[k]
            tot['values'] += ref.numel(); tot['cache_bytes'] += wden.numel() * 2
            res['per_linear'].append(r)
            if (N, K) not in seen:
                seen[(N, K)] = 1; t = {}
                for m in (16, 32, 64, 128):
                    xm = x[:m].contiguous() if m <= MF else torch.randn(m, K, device=dev).to(torch.bfloat16)
                    t[m] = dict(cur=tm_(lambda: WC.w4m(xm, lin)), w4c=tm_(lambda: WC.w4c(xm, lin)), flin=tm_(lambda: F.linear(xm, wden)), dense=tm_(lambda: lin.dense()) if m == 16 else None)
                res['shapes'][f'{N}x{K}'] = dict(count=sum(1 for _, l2 in lins if (l2.out_features, l2.in_features) == (N, K)), ms=t)
                say('shape', N, K, json.dumps(t))
            lin._wd = None
            if any(r[k] for k in ('w4c_dense_differ', 'w4c_tri_differ', 'rowinv_cur_differ', 'rowinv_w4c_differ')): say('DIFF', json.dumps(r))
    # per-step W4 time: sum over linears of count x ms at each M
    step = {m: {v: sum(s['count'] * s['ms'][m][v] for s in res['shapes'].values()) for v in ('cur', 'w4c', 'flin')} for m in (16, 32, 64, 128)}
    res['tot'] = tot; res['per_step_ms'] = step
    json.dump(res, open(f'{out}/unit12.json', 'w'), indent=1)
    say('TOTAL', json.dumps(tot)); say('PER_STEP_MS', json.dumps(step))
    sys.exit(0)

# ---------------------------------------------------------------- prof
cases = sys.argv[3].split(','); NTOK = int(sys.argv[4]) if len(sys.argv) > 4 else 48
Bs = [int(b) for b in (sys.argv[5] if len(sys.argv) > 5 else '128,8').split(',')]
J = f'{E98}/results/freeze_s2/rows.json,{E98}/results/freeze_s3/rows.json,{E98}/results/freeze_s4/rows.json'
ROW = dict(A3='A3', S2='S2_GGA_PW', S3='S3_GGA44')
its = json.load(open(f'{lib97.E90}/results/items/items.json'))
enc = lambda x: tok(tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids
ids = [enc(its[i]) for i in range(max(Bs))]


def spec(case):
    if case.startswith('U'): return case, None, None
    if case == 'Sb': return 'U4', None, 'BF16'
    lab, pk, st, _ = G98.resolve(ROW[case], J); return lab, pk, st


def run(case, B, w4c, graph=True, profile=False):
    EH.W4C = w4c
    lab, pk, st = spec(case)
    eng, ctx = EH.build(model, tok, att, lab, pk, st, graph=graph)
    T = []; n = [0]; step0 = eng.step; prof = {}
    def step(sl, toks):
        n[0] += 1
        if profile and n[0] == 20:
            prof['p'] = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]); prof['p'].__enter__()
        torch.cuda.synchronize(); t = time.time(); r = step0(sl, toks); torch.cuda.synchronize(); T.append(time.time() - t)
        if profile and n[0] == 21:
            prof['p'].__exit__(None, None, None); p = prof['p'].key_averages()
            open(f'{out}/prof_{case}_B{B}_cuda.txt', 'w').write(p.table(sort_by='cuda_time_total', row_limit=40))
            open(f'{out}/prof_{case}_B{B}_cpu.txt', 'w').write(p.table(sort_by='cpu_time_total', row_limit=25))
        return r
    eng.step = step
    smp = EF.Sampler('prod'); tc = []
    def choose(lg, rows):
        torch.cuda.synchronize(); t = time.time(); r = smp(lg, rows); tc.append(time.time() - t); return r
    items = [dict(ids=ids[i], cap=NTOK, key=i, ent=[], marg=[], lp=[], gen=torch.Generator().manual_seed(SEED_BASE + int(its[i]['idx']))) for i in range(B)]
    torch.cuda.synchronize(); t0 = time.time()
    with torch.no_grad(), rt.context(), ctx(): res = eng.run(items, B, 34304, choose)
    wall = time.time() - t0
    st_ = T[5:] if len(T) > 10 else T
    rec = dict(case=case, B=B, w4c=w4c, graph=graph, profile=profile, ntok=NTOK, wall=wall, steps=len(T), step_ms_mean=1e3 * sum(st_) / len(st_), step_ms_min=1e3 * min(st_),
               choose_ms_mean=1e3 * sum(tc[B:]) / max(1, len(tc[B:])), peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30, graph_info=eng.graph_info)
    toks = {i['key']: list(i['_gen']) for i in items}
    if not profile:
        json.dump({i['key']: dict(gen=i['_gen'], marg=i['marg'], lp=i['lp'], ent=i['ent']) for i in items},
                  open(f'{out}/toks_{case}_B{B}_MF{MF}_w4c{int(w4c)}.json', 'w'))
    del eng; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    return rec, toks


R = []
for case in cases:
    for B in Bs:
        r0, t0_ = run(case, B, False); say(json.dumps(r0))
        r1, t1_ = run(case, B, True); r1['tokens_identical_items'] = sum(t0_[k] == t1_[k] for k in t0_); r1['items'] = len(t0_)
        r1['first_diff'] = {k: next((j for j, (a, b) in enumerate(zip(t0_[k], t1_[k])) if a != b), None) for k in t0_ if t0_[k] != t1_[k]}
        say(json.dumps(r1)); R += [r0, r1]
        rp, _ = run(case, B, False, graph=False, profile=True); say(json.dumps(rp)); R.append(rp)
    for mod in list(sys.modules.values()):
        pass
    for _, m in model.named_modules():
        if isinstance(m, Q.W4Linear): m._wd = None
    torch.cuda.empty_cache()
json.dump(R, open(f'{out}/prof12_{"_".join(cases)}.json', 'w'), indent=1)
say('DONE')
