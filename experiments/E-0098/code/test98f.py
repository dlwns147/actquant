"""E-0098 exec_10 acceptance tests of engine98f (RTXPro6000). usage: test98f.py <test> <case> <out_dir> [NTOK=1024]
tests:
  unit   kernels on random data: attention kernel vs a dense fp32 reference over every width / stage layout; W4 GEMM vs F.linear (no model case: 'none')
  batch  8 items (math|40, math|90 first, as exec_7), production sampler and seeds, NTOK tokens:
           B1 (each item alone), Bmax (largest B that fits, <= 200 items), mv (192 filler items cap 300 first, the 8 last: they start in
           slice 2 and are MOVED by compaction), short (B 8, Tmax from cap NTOK instead of 32,768), eager (B 8, no CUDA graph);
           every run's 8 token lists must equal B1's. tok/s and peak GiB of Bmax (acceptance 5).
  known  2 items x 700 tokens at B 1: stored packed K / V == gen98 FakeEngine.quantize_row on the raw K / V of this run (KV cases),
         state decode == codec fake value (S2, S3)
  w4     real decode inputs of every W4 linear (8 rows, steps 1-3): w4mm vs F.linear(x, deq weight): max abs, max rel, frac bitwise
cases: A3, U2 (= A1 = S4's pairing), A2, A5, S2, S3, A0 (W4 + BF16 KV), fp (BF16 weights + BF16 KV)"""
import engine98f as EF                       # first: sets MF before hyb93b
import json, os, sys, time, types
import torch
import torch.nn.functional as F
import hyb93b as H, hyb93hp as HP, engine93hq as Q, lib97, gen98 as G, packed98 as P
from sampler import SEED_BASE

test, case, out = sys.argv[1:4]; NTOK = int(sys.argv[4]) if len(sys.argv) > 4 else 1024
os.makedirs(out, exist_ok=True); E98 = os.environ['E98']; MF = EF.MF
J = f'{E98}/results/freeze_s2/rows.json,{E98}/results/freeze_s3/rows.json'
LOG = open(f'{out}/{test}_{case}.log', 'a')
def say(*a):
    m = ' '.join(str(x) for x in a); print(m, flush=True); LOG.write(m + '\n'); LOG.flush()


# ------------------------------------------------------------------------------------------------ unit (no model)
if test == 'unit':
    torch.manual_seed(0); dev = 'cuda'; res = dict(attn=[], w4=[])
    class E_: pass
    nkv, D, R = 4, 256, 4; Hh = nkv * R; Tcap = 4096
    for stages in ([(16, 16, 2048)], [(8, 8, 3072)], [(4, 4, Tcap)], [(3, 3, Tcap)], [(2, 2, Tcap)], [(2, 4, Tcap)], [(3, 2, Tcap)]):
        e = E_(); e.nkv, e.hd, e.dev = nkv, D, dev; e.probe = {0: dict(kind='static', bk=stages[0][0], bv=stages[0][1])}
        Ly = P.ArenaLayer(e, 0, Tcap); wk, wv, T = stages[0]
        dones = torch.tensor([0, 32, 1024, 1056, 2016] + [T - 32] + [64] * (MF - 6), dtype=torch.long)[:MF]
        lens = dones + torch.randint(0, 33, (MF,))
        Kr = {}; Vr = {}
        for r in range(MF):
            d = int(dones[r])
            K = (torch.randn(nkv, max(d, 32), D, device=dev) * 2).to(torch.bfloat16); V = torch.randn(nkv, max(d, 32), D, device=dev).to(torch.bfloat16)
            if d: Ly.put_all(r, 'K', wk, T, K[:, :d]); Ly.put_all(r, 'V', wv, T, V[:, :d])
            Kr[r] = Ly.get(r, 'K', wk, T, d) if d else None; Vr[r] = Ly.get(r, 'V', wv, T, d) if d else None
        Ly.wk.copy_(torch.randn_like(Ly.wk.float()).to(torch.bfloat16)); Ly.wv.copy_(torch.randn_like(Ly.wv.float()).to(torch.bfloat16))
        meta = torch.tensor([[wk, wv, T]] * MF, dtype=torch.int32, device=dev)
        q = torch.randn(MF, Hh, D, device=dev); sc = D ** -0.5
        got = EF.attend_arena(q, Ly, meta, dones.to(dev), lens.to(dev), sc, (Tcap + 1023) // 1024)
        got2 = EF.attend_arena(q, Ly, meta, dones.to(dev), lens.to(dev), sc, 34)                      # more (empty) splits: Tmax change
        perm = torch.randperm(MF);
        err = 0.0
        for r in range(MF):
            d = int(dones[r]); n = int(lens[r]); W = HP.W; j = torch.arange(W, device=dev)
            valid = ((j - d) % W) <= (n - d)
            Ks = [Ly.wk[r].float()[:, valid]]; Vs = [Ly.wv[r].float()[:, valid]]
            if d: Ks.insert(0, Kr[r].float()); Vs.insert(0, Vr[r].float())
            Kc = torch.cat(Ks, 1); Vc = torch.cat(Vs, 1)
            s = torch.einsum('hrd,htd->hrt', q[r].view(nkv, R, D).double(), Kc.double()) * sc
            ref = torch.einsum('hrt,htd->hrd', torch.softmax(s, -1), Vc.double()).reshape(Hh, D)
            err = max(err, float((got[r].double() - ref).abs().max()))
        res['attn'].append(dict(stage=stages[0], max_abs_vs_fp64=err, extra_splits_bitwise=bool(torch.equal(got, got2))))
        say('attn', stages[0], 'max abs vs fp64 ref', f'{err:.2e}', 'extra empty splits bitwise', torch.equal(got, got2))
    for (N, K) in ((2560, 2560), (8192, 2560), (1024, 2560), (2560, 4096), (9216, 2560), (2560, 9216)):
        codes = torch.randint(-2 ** 31, 2 ** 31 - 1, (N, K // 8), dtype=torch.int32, device=dev); scale = torch.rand(N, K // 128, device=dev) * 0.01
        zero = torch.randint(0, 16, (N, K // 128), dtype=torch.uint8, device=dev); sv = torch.rand(K, device=dev) + 0.5
        lin = Q.W4Linear(N, K, codes, scale, zero, sv)
        x = torch.randn(MF, K, device=dev).to(torch.bfloat16); ref = F.linear(x, lin.dense()); got = EF.w4mm(x, lin)
        x2 = x.clone(); x2[1:] = torch.randn_like(x2[1:].float()).to(torch.bfloat16)
        inv = torch.equal(EF.w4mm(x2, lin)[0], got[0])
        d = (got.float() - ref.float()).abs()
        def tm_(f, n=20):
            f(); torch.cuda.synchronize(); e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True); e0.record()
            for _ in range(n): f()
            e1.record(); torch.cuda.synchronize(); return e0.elapsed_time(e1) / n
        r = dict(N=N, K=K, max_abs=float(d.max()), max_rel=float(d.max() / ref.float().abs().max()), frac_bitwise=float((got == ref).float().mean()), row_invariant=inv,
                 ms_w4mm=tm_(lambda: EF.w4mm(x, lin)), ms_deq_linear=tm_(lambda: F.linear(x, lin.dense())))
        res['w4'].append(r); say('w4', json.dumps(r))
    json.dump(res, open(f'{out}/unit.json', 'w'), indent=1); say('DONE'); sys.exit(0)


# ------------------------------------------------------------------------------------------------ model cases
its = json.load(open(f'{lib97.E90}/results/items/items.json'))
first = [x for i in ('math|40', 'math|90') for x in its if x['id'] == i]; order = first + [x for x in its if x not in first]
model, tok, rt, wck = lib97.load(fp=(case == 'fp')); att = H.Engine(model).att
impl = model.config.get_text_config()._attn_implementation
enc = lambda x: tok(tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids
Pmax = max(len(enc(x)) for x in its)
Tm = lambda cap: max(((Pmax + cap + 16 + 511) // 512) * 512, 34304) if cap >= 32768 else ((Pmax + cap + 16 + 511) // 512) * 512
if case in ('U2', 'A0', 'fp'): label, pick, state = ('U2' if case == 'U2' else 'U16'), None, None
else: label, pick, state, _ = G.resolve(dict(A3='A3', A2='A2', A5='A5', S2='S2_GGA_PW', S3='S3_GGA44')[case], J)
say(f'case {case} label {label} state {state} MF {MF} attn {impl} wcheck {wck}')


def make(graph=True, capture=False, check=False):
    return EF.build(model, tok, att, label, pick, state, capture=capture, check=check, graph=graph)


def items_of(use, cap):
    return [dict(ids=enc(x), cap=cap, key=x['id'], gen=torch.Generator().manual_seed(SEED_BASE + int(x['idx'])), top=[], ent=[], marg=[], lp=[]) for x in use]


if test == 'batch':
    eng, ctx = make(); smp = EF.Sampler('top2'); keep = [x['id'] for x in order[:8]]; res = {}
    per = P.seq_bytes(eng, P.up(Tm(32768), 1024)) + 0.05 * 2 ** 30
    nfit = int((torch.cuda.mem_get_info()[0] - 10 * 2 ** 30) / per) // MF * MF
    Bmax = min(200, nfit); say('per-seq GiB', per / 2 ** 30, 'fits', nfit, 'Bmax', Bmax)

    def go(name, use, B, Tmax, graph=True, caps=None):
        eng.use_graph = graph and eng.state_store is None; eng.graph_info = dict(captured=0, failed=None, replays=0); eng.stats = dict(moves=0, forwards=0)
        eng._slices = []; eng._cur_slice = None; g = {}; ntot = [0]
        if eng.state_store: eng.state_store.slices = []
        torch.cuda.empty_cache()
        it = items_of(use, NTOK)
        if caps:
            for x in it:
                if x['key'] not in keep: x['cap'] = caps
        def on_done(x):
            ntot[0] += len(x['_gen'])
            if x['key'] in keep: g[x['key']] = dict(gen=list(x['_gen']), top=x['top'])
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t0 = time.time()
        with torch.no_grad(), rt.context(), ctx(): r = eng.run(it, B, Tmax, smp, on_done=on_done)
        sec = time.time() - t0
        rec = dict(case=case, run=name, B=B, MF=MF, Tmax=Tmax, ntok=NTOK, sec=sec, tok_per_s=ntot[0] / sec, n_tokens=ntot[0], peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30,
                   graph=dict(eng.graph_info), moves=eng.stats['moves'], forwards=eng.stats['forwards'], items=g)
        base = res.get('B1')
        if base:
            rec['same_tokens'] = sum(g[k]['gen'] == base['items'][k]['gen'] for k in keep); rec['same_top2'] = sum(g[k]['top'] == base['items'][k]['top'] for k in keep)
            rec['first_diff'] = [next((i for i, (a, b) in enumerate(zip(g[k]['gen'], base['items'][k]['gen'])) if a != b), None) for k in keep]
        res[name] = rec; json.dump(rec, open(f'{out}/batch_{case}_{name}.json', 'w'))
        say(case, name, f'B {B} Tmax {Tmax} {sec:.0f}s {rec["tok_per_s"]:.0f} tok/s peak {rec["peak_gib"]:.1f} GiB graph {rec["graph"]} moves {rec["moves"]} fwd {rec["forwards"]}',
            f'identical to B1: tokens {rec.get("same_tokens")}/8 top2 {rec.get("same_top2")}/8 first_diff {rec.get("first_diff")}')

    B1 = {}
    fb1 = f'{out}/batch_{case}_B1.json'
    if os.path.exists(fb1): B1 = json.load(open(fb1))['items']; say(case, 'B1 reused from', fb1)      # a finished B1 run of the same code is not repeated
    for x in (order[:8] if not B1 else []):                                  # B 1: each item alone (one slice, slot 0)
        eng._slices = []; it = items_of([x], NTOK)
        if eng.state_store: eng.state_store.slices = []
        with torch.no_grad(), rt.context(), ctx(): eng.run(it, 1, Tm(32768), smp, on_done=lambda y: B1.update({y['key']: dict(gen=list(y['_gen']), top=y['top'])}))
    res['B1'] = dict(items=B1); json.dump(dict(case=case, run='B1', items=B1), open(fb1, 'w')); say(case, 'B1 done')
    go('Bmax', order[:Bmax], Bmax, Tm(32768))
    fill = order[8:8 + (Bmax - 8)]
    go('mv', fill + order[:8], Bmax, Tm(32768), caps=300)
    go('short', order[:8], 8, Tm(NTOK))
    if eng.state_store is None: go('eager', order[:8], 8, Tm(32768), graph=False)
    import gdn98f; say('gdn patched', getattr(eng, 'gdn', 0), json.dumps(gdn98f.STATS)); say('DONE')

elif test == 'known':
    # oracle inputs = the rotated K / V exactly as the engine computed them (same op and shape as the engine's rot(): the join's
    # [nkv, L, D] call for the prompt, the ring update's [MF, nkv, 1, D] call per step); re-rotating them in another shape flips
    # rare BF16 roundings (exec_10 first run: 5 / 12.1M values, all in A3's 16-bit stage), which is not a codec property.
    def upd(s, k, v, *a, **kw):
        if s.e.capture is not None: s.e.capture.setdefault(s.li, []).append((HP.rot(k)[0, :, 0].clone(), HP.rot(v)[0, :, 0].clone()))
        return HP.PKLayer.update(s, k, v, *a, **kw)
    P.ArenaLayer.update = upd
    _join = EF.SliceF.join
    def join(s, r, c1, L):
        K = {i: HP.rot(c1.layers[i].keys[0]) for i in s.e.att}; V = {i: HP.rot(c1.layers[i].values[0]) for i in s.e.att}
        _join(s, r, c1, L)
        if s.e.capture is not None:
            for i in s.e.att: s.e.capture[i] = [(K[i][:, p].clone(), V[i][:, p].clone()) for p in range(L)]
    EF.SliceF.join = join
    kvcase = state is None; rec = dict(case=case, ntok=NTOK, wcheck=wck, items={}, oracle='engine-rotated inputs')
    for x in order[:2]:
        eng, ctx = make(graph=False, capture=kvcase, check=True); it = items_of([x], NTOK); got = {}; info = {}
        smp = EF.Sampler('top2')
        def smp2(lg, rows):
            sl = eng._slices[-1] if eng._slices else None
            if sl is not None and sl.items[0] is not None and sl.rows[0] is not None:
                info['rows'] = {i: list(v) for i, v in sl.rows[0].items()}; info['done'] = sl.done.get(0, 0)
            return smp(lg, rows)
        with torch.no_grad(), rt.context(), ctx(): eng.run(it, 1, Tm(32768), smp2, on_done=lambda y: got.update(gen=list(y['_gen'])))
        r = dict(n=len(got['gen']))
        if kvcase:
            sl = eng._slices[-1]; L = len(it[0]['ids']); n_end = len(eng.capture[att[0]]); Hm = HP.hadamard(eng.hd, eng.dev)
            raw = {i: [torch.stack([c[a] for c in eng.capture[i]], 1) for a in (0, 1)] for i in att}
            stub = types.SimpleNamespace(_target=eng._target)
            fsl = types.SimpleNamespace(done={}, stage=[{}], specs=[eng.specs_of(L)],
                                        cache=types.SimpleNamespace(layers={i: types.SimpleNamespace(keys=[raw[i][0].clone()], values=[raw[i][1].clone()]) for i in att}))
            for n in range(L, n_end + 1): G.FakeEngine.quantize_row(stub, fsl, 0, n)
            d = fsl.done[0]; kv = dict(positions=d, engine_done=info['done'], bitwise=True, values=0, differ=0, max_abs_diff=0.0, stages=[])
            for i in att:
                Ly = sl.cache.layers[i]; stages, _, cur = info['rows'][i]; wk, wv, T = stages[cur]; kv['stages'].append(cur)
                for role, w, buf in (('K', wk, fsl.cache.layers[i].keys[0]), ('V', wv, fsl.cache.layers[i].values[0])):
                    g_ = Ly.get(0, role, w, T, d); e_ = buf[:, :d]
                    kv['bitwise'] &= torch.equal(g_, e_); kv['values'] += e_.numel(); kv['differ'] += int((g_.view(torch.int16) != e_.view(torch.int16)).sum())
                    kv['max_abs_diff'] = max(kv['max_abs_diff'], float((g_.float() - e_.float()).abs().max()))
            r['kv'] = kv
        else:
            st = eng.state_store; r['state_mismatch'] = dict(st.mism)
            for h in st.handles: h.remove()
        rec['items'][x['id']] = r; say(case, x['id'], json.dumps(r))
        if not kvcase: break
    json.dump(rec, open(f'{out}/known_{case}.json', 'w')); say('DONE')

elif test == 'gdn':                                      # fused GDN kernel vs HF's own function on the same inputs (env E98F_GDN_CHECK=1)
    import gdn98f
    eng, ctx = make(graph=False); smp = EF.Sampler('top2')
    with torch.no_grad(), rt.context(), ctx(): eng.run(items_of(order[:8], NTOK), 8, Tm(32768), smp)
    rec = dict(case=case, patched=eng.gdn, ntok=NTOK, **gdn98f.STATS); json.dump(rec, open(f'{out}/gdn_{case}.json', 'w')); say('gdn', json.dumps(rec)); say('DONE')

elif test == 'w4':
    eng, ctx = make(graph=False); recs = {}; names = {}
    for n, m in model.named_modules():
        if isinstance(m, Q.W4Linear): names[m] = n
    calls = [0]
    def hook(m, a, o):
        x = a[0]
        if not EF.ON['w4'] or x.numel() // x.shape[-1] != MF: return
        x2 = x.reshape(MF, -1); ref = F.linear(x2, m.dense()); got = o.reshape(MF, -1)
        rows = slice(0, 8); d = (got[rows].float() - ref[rows].float()).abs()
        k = names[m].split('.')[-1] if 'mlp' in names[m] or 'self_attn' in names[m] else 'gdn.' + names[m].split('.')[-1]
        s = recs.setdefault(k, dict(n=0, max_abs=0.0, max_rel=0.0, min_frac_bitwise=1.0))
        s['n'] += 1; s['max_abs'] = max(s['max_abs'], float(d.max())); s['max_rel'] = max(s['max_rel'], float(d.max() / ref[rows].float().abs().max().clamp_min(1e-30)))
        s['min_frac_bitwise'] = min(s['min_frac_bitwise'], float((got[rows] == ref[rows]).float().mean()))
    hs = [m.register_forward_hook(hook) for m in names]
    smp = EF.Sampler('top2')
    with torch.no_grad(), rt.context(), ctx(): eng.run(items_of(order[:8], 4), 8, Tm(32768), smp)
    for h in hs: h.remove()
    json.dump(recs, open(f'{out}/w4_{case}.json', 'w'), indent=1)
    for k, v in sorted(recs.items()): say('w4', k, json.dumps(v))
    say('DONE')
